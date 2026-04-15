# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import concurrent.futures
import importlib
import logging
import os
import time
from copy import deepcopy
from typing import Dict, List, Counter

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from tensordict import TensorDict

from verl import DataProto
from verl.third_party.vllm import vllm_version
from verl.utils.debug import GPUMemoryLogger
from verl.utils.torch_functional import get_response_mask, pad_sequence_to_length
from verl.workers.rollout.tools.base_tool import BaseTool
from verl.workers.rollout.vllm_rollout.vllm_rollout_spmd import vLLMRollout, _pre_process_inputs, _repeat_interleave
import math
logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


def _load_tool_from_config(tool_config: DictConfig) -> BaseTool:
    """Dynamically loads a tool from its configuration."""
    module_path, class_name = tool_config.class_path.rsplit('.', 1)
    try:
        module = importlib.import_module(module_path)
        
        tool_class = getattr(module, class_name)
        
        tool_params = OmegaConf.to_container(tool_config.get('params', {}), resolve=True)
        
        tool_instance = tool_class(**tool_params)
        
        return tool_instance
    except ImportError as e:
        logger.error(f"Failed to import module {module_path}: {e}")
        raise
    except AttributeError as e:
        logger.error(f"Failed to find class {class_name} in module {module_path}: {e}")
        raise
    except TypeError as e:
        logger.error(f"Failed to instantiate {class_name} with provided parameters: {e}")
        raise
    except Exception as e:
        logger.error(f"Unexpected error loading tool from {tool_config.class_path}: {e}")
        raise


def mean_nonzero(tensor):
    """
    Calculate the mean of all non-zero elements in a tensor.
    
    Args:
        tensor: A PyTorch tensor (works for any dimension, not just 2D)
    
    Returns:
        The mean of non-zero elements, or 0 if all elements are zero
    """
    # Create a boolean mask for non-zero elements
    mask = tensor != 0
    
    # Select non-zero elements
    nonzero_elements = tensor[mask]
    
    # Calculate mean if there are non-zero elements
    if nonzero_elements.numel() > 0:
        return nonzero_elements.mean().item()
    else:
        return 0.0  # Return 0 if all elements are zero


class vLLMRolloutWithTools(vLLMRollout):
    """
    An advanced vLLM rollout engine capable of handling multiple tools like
    code interpreters and search engines during generation.

    This class extends vLLMRollout by orchestrating a multi-step generation
    process where the language model can emit special tokens to trigger external
    tools. The tool outputs are then fed back into the model to continue
    generation.
    """

    def __init__(self, model_path: str, config: DictConfig, tokenizer, model_hf_config, **kwargs):
        super().__init__(model_path, config, tokenizer, model_hf_config, **kwargs)
        self.tokenizer = tokenizer

        tools_config = self.config.get("tools", OmegaConf.create({}))
        self.tool_call_limit = tools_config.get("call_limit", 5)
        self.max_tool_workers = tools_config.get("max_workers", 64)
        self.tool_timeout = tools_config.get("timeout", 120)
        self.tool_retry_count = tools_config.get("retry_count", 3)
        self.tool_verbose_logging = tools_config.get("verbose_logging", False)

        
        self.tools: Dict[str, BaseTool] = {}
        if "tool_instances" in tools_config:
            for tool_name, tool_config in tools_config.tool_instances.items():
                logger.info(f"Loading tool '{tool_name}' from {tool_config.class_path}")
                try:
                    tool_instance = _load_tool_from_config(tool_config)
                    self.tools[tool_instance.trigger_tag] = tool_instance
                except Exception as e:
                    logger.error(f"Could not initialize tool '{tool_name}'. Please check your configuration. Error: {e}")
                    if tools_config.get("fail_on_error", False):
                        raise

        self.stop_sequences = [f"</{tag}>" for tag in self.tools.keys()]
        self.logprobs = 10 # entropy

        if not self.tools:
            logger.warning(
                "vLLMRolloutWithTools initialized, but no tools were configured.")

        self.executor = concurrent.futures.ThreadPoolExecutor(max_workers=self.max_tool_workers)

    def __del__(self):
        self.executor.shutdown(wait=False)

    def _extract_content(self, text: str, tag: str) -> str:
        """Extracts content from within the last <tag>...</tag> block."""
        try:
            start_tag = f"<{tag}>"
            end_tag = f"</{tag}>"
            end_pos = text.rindex(end_tag)
            start_pos = text.rindex(start_tag, 0, end_pos)
            return text[start_pos + len(start_tag):end_pos].strip()
        except ValueError:
            logger.warning(
                f"Could not extract content for tag '{tag}' from text: {text}")
            return ""

    
    def _extract_content_with_positions(self, text: str, tag: str) -> tuple[str, int, int]:
        """Extracts content and returns (content, char_start, char_end). (mengli)"""
        try:
            start_tag = f"<{tag}>"
            end_tag = f"</{tag}>"
            end_pos = text.rindex(end_tag)
            start_pos = text.rindex(start_tag, 0, end_pos)
            content_start = start_pos + len(start_tag)
            content_end = end_pos
            content = text[content_start:content_end].strip()
            
            # Adjust char positions if we stripped whitespace
            # Find where the stripped content actually starts
            stripped_start = text.find(content, content_start)
            if stripped_start == -1:
                stripped_start = content_start
            stripped_end = stripped_start + len(content)
            
            return content, stripped_start, stripped_end
        except ValueError:
            logger.warning(f"Could not extract content for tag '{tag}' from text: {text}")
            return "", -1, -1

    def _char_to_token_positions(self, token_ids: list, char_start: int, char_end: int) -> tuple[int, int]:
        """Maps character positions to token indices in the token_ids list. (mengli)"""
        if char_start < 0 or char_end < 0:
            return -1, -1
        
        token_start, token_end = None, None
        current_pos = 0
        
        for idx, token_id in enumerate(token_ids):
            token_text = self.tokenizer.decode([token_id])
            token_len = len(token_text)
            
            # Find start token
            if token_start is None and current_pos + token_len > char_start:
                token_start = idx
            
            # Find end token (inclusive)
            if token_end is None and current_pos + token_len >= char_end:
                token_end = idx + 1  # exclusive end
                break
            
            current_pos += token_len
    
        return token_start or 0, token_end or len(token_ids)

    def _execute_tool_with_retry(self, tool, content):
        retry_count = 0
        start_time = time.time()
        success = False
        
        while retry_count < self.tool_retry_count:
            try:
                result_text = tool.execute(content)
                if result_text:
                    success = True
                    execution_time = time.time() - start_time
                    return {
                        "success": True,
                        "retry_count": retry_count,
                        "execution_time": execution_time,
                        "result": result_text
                    }
                else:
                    logger.warning(f"Tool({tool.trigger_tag}) returned empty output. Retrying {retry_count + 1}/{self.tool_retry_count}")
                    retry_count += 1
            except Exception as e:
                logger.error(f"Tool({tool.trigger_tag}) execution failed. Retrying {retry_count + 1}/{self.tool_retry_count}: {e}")
                retry_count += 1
        
        execution_time = time.time() - start_time
        logger.warning(f"Tool({tool.trigger_tag}) execution failed after {self.tool_retry_count} retries. Appending EOS.")
        return {
            "success": False,
            "retry_count": retry_count,
            "execution_time": execution_time,
            "result": ""
        }

    def _calc_entropy(self, logprobs):
            if not logprobs:
                return 0.0
            p_list = [math.exp(l) for l in logprobs]
            entropy = -sum(p * l for p, l in zip(p_list, logprobs))
            return entropy


    def _sigmoid(self, x):
        """Sigmoid activation function"""
        return 1 / (1 + np.exp(-x))

    def _calculate_relative_entropy(self, entropy_list, epsilon: float = 1e-6,):
        """
        Calculate relative entropy for RL rollouts using global statistics.
        
        Parameters:
        -----------
        entropy_list : list of lists
            Each inner list contains entropy values for actions in a rollout
            entropy_list[i][t] = H_{i,t} (entropy of action t in rollout i)
        
        Returns:
        --------
        relative_entropy : list of lists
            Relative entropy values with same structure as input
        stats : dict
            Dictionary containing 'mean' and 'std' for reference
        """
        # Calculate per-sequence relative entropy
        relative_entropy = []
        stats = {'mean': [], 'std': []}
        for rollout_entropies in entropy_list:
            H_i = np.array(rollout_entropies)
            H_mean = np.mean(H_i)
            H_std = np.std(H_i)
            normalized = (H_i - H_mean) / (H_std + epsilon)
            rollout_relative_entropy = self._sigmoid(- normalized)
            relative_entropy.append(rollout_relative_entropy.tolist())
            stats['mean'].append(H_mean)
            stats['std'].append(H_std)

        return relative_entropy, stats


    @GPUMemoryLogger(role="vllm rollout spmd with tools", logger=logger)
    @torch.no_grad()
    def generate_sequences(self, prompts: DataProto, **kwargs) -> DataProto:
        if vllm_version in ('0.5.4', '0.6.3') and self.config.free_cache_engine:
            self.inference_engine.init_cache_engine()

        input_ids = prompts.batch['input_ids']
        attention_mask = prompts.batch['attention_mask']
        position_ids = prompts.batch['position_ids']
        eos_token_id = self.tokenizer.eos_token_id
        batch_size = input_ids.size(0)
        
        # 初始化工具调用统计信息
        tool_metrics = {
            "tools/total_calls": 0,
            "tools/successful_calls": 0,
            "tools/failed_calls": 0,
            "tools/total_execution_time": 0.0,
            "tools/avg_execution_time": 0.0,
            "tools/max_execution_time": 0.0,
            "tools/max_retries": 0,
            "tools/total_retries": 0,
            "tools/call_limit_reached_count": 0,
        }
        
        # 每个工具的统计信息
        calls_per_tool = Counter()
        success_per_tool = Counter()
        total_time_per_tool = Counter()

        do_sample = prompts.meta_info.get('do_sample', True)
        is_validate = prompts.meta_info.get('validate', False)
        
        # 更新采样参数设置
        if not do_sample:
            kwargs.update({
                'best_of': 1, 'top_p': 1.0, 'top_k': -1,
                'min_p': 0.0, 'temperature': 0, 'n': 1
            })
        elif is_validate:
            kwargs.update({
                'top_k': self.config.val_kwargs.top_k,
                'top_p': self.config.val_kwargs.top_p,
                'temperature': self.config.val_kwargs.temperature,
                'n': 1
            })
        
        # fix oov error
        kwargs["allowed_token_ids"] = list(self.tokenizer.get_vocab().values())

        with self.update_sampling_params(**kwargs):
            num_samples = self.sampling_params.n

            prompt_token_ids_list = [_pre_process_inputs(self.pad_token_id, prompt) for prompt in input_ids]

            # State for each sample in the batch
            curr_inputs = []
            init_inputs = []
            result_masks = []
            withobs_result_masks = []
            action_only_masks = []
            call_counters = []
            active_indices = []
            action_entropy_estimates = []
            observation_token_spans = []
            
            # 创建初始样本
            for i, ids in enumerate(prompt_token_ids_list):
                for _ in range(num_samples):
                    curr_inputs.append(ids.copy())
                    init_inputs.append(ids.copy())
                    result_masks.append([])
                    withobs_result_masks.append([])
                    action_only_masks.append([])
                    call_counters.append(0)
                    active_indices.append(len(curr_inputs) - 1)
                    action_entropy_estimates.append([])
                    observation_token_spans.append([])

            max_len = self.config.response_length

            while active_indices:
                active_prompts = [curr_inputs[i] for i in active_indices]

                # Update max_tokens for each active sample
                with self.update_sampling_params(
                    n=1,
                    stop=self.stop_sequences,
                    max_tokens=max(1, max((max_len - (len(curr_inputs[i]) - len(init_inputs[i])) for i in active_indices))),
                    detokenize=True,
                    logprobs = self.logprobs
                ):
                    outputs = self.inference_engine.generate(
                        prompt_token_ids=active_prompts,
                        sampling_params=self.sampling_params,
                        use_tqdm=False
                    )
                tool_requests: Dict[str, List[Dict]] = {tag: [] for tag in self.tools}
                next_active_indices = []

                # extract tool call 
                for i, out_idx in enumerate(active_indices):
                    output = outputs[i]
                    generated_tokens = output.outputs[0].token_ids
                    
                    curr_inputs[out_idx].extend(generated_tokens)
                    result_masks[out_idx].extend([1] * len(generated_tokens))
                    withobs_result_masks[out_idx].extend([1] * len(generated_tokens))
                    previous_mask_len = len(action_only_masks[out_idx])
                    action_only_masks[out_idx].extend([0] * len(generated_tokens))

                    finish_reason = output.outputs[0].finish_reason
                    stop_reason = output.outputs[0].stop_reason

                    is_tool_call = finish_reason == 'stop' and stop_reason in self.stop_sequences
                    
                    # Debug information
                    decoded_text = self.tokenizer.decode(generated_tokens, skip_special_tokens=True)
                    logger.debug(f"  Sample {out_idx} output:")
                    # logger.debug(f"  Token IDs: {generated_tokens}")
                    logger.debug(f"  Text: {decoded_text}")
                    logger.debug(f"  Finish reason: {finish_reason}")
                    logger.debug(f"  Stop reason: {stop_reason}")
                    logger.debug(f"  Is tool call: {is_tool_call}")
                    logger.debug(f"  Tool: {stop_reason.strip('</>') if is_tool_call else 'No tool call'}")

                    if is_tool_call:
                        tag = stop_reason.strip("</>")
                        if call_counters[out_idx] < self.tool_call_limit:
                            call_counters[out_idx] += 1
                            output_text = self.tokenizer.decode(generated_tokens)

                            #### action (tool call) entropy calculation start
                            # Extract content with character positions
                            content, char_start, char_end = self._extract_content_with_positions(output_text, tag)
                            token_start, token_end = self._char_to_token_positions(
                                generated_tokens, char_start, char_end
                            )
                            logprobs = []
                            # calculate token logprob between token_start and token_end
                            vocab_size = len(self.tokenizer.get_vocab())
                            entropy_norm_factor = math.log(vocab_size)
                            assert token_start < len(output.outputs[0].logprobs) and token_end <= len(output.outputs[0].logprobs), f"token idx out of range! start: {token_start}, end: {token_end}, total: {len(output.outputs[0].logprobs)}"
                            action_only_masks[out_idx][previous_mask_len + token_start: previous_mask_len + token_end] = [1] * (token_end - token_start)
                            for j in range(token_start, token_end):
                                try:
                                    logprob_info = output.outputs[0].logprobs[j]
                                except Exception:
                                    logprob_info = output.outputs[0].logprobs[-1]
                                    logger.debug("Error getting the logprob, using the last token instead")
                                token_list = list(logprob_info.values())
                                token_logprobs = [token.logprob for token in token_list]
                                logprobs.extend(token_logprobs)
                            if logprobs:
                                entropy = self._calc_entropy(logprobs) / entropy_norm_factor
                            else:
                                entropy = 0.0

                            # add to list to record the values, 
                            action_entropy_estimates[out_idx].append(entropy)

                            #### action (tool call) entropy calculation end

                            if content:
                                tool_requests[tag].append({"index": out_idx, "content": content})
                                next_active_indices.append(out_idx)
                                tool_metrics["tools/total_calls"] += 1
                                calls_per_tool[tag] += 1
                        else:
                            logger.warning(f"Tool call limit reached for sample {out_idx}. Appending EOS.")
                            curr_inputs[out_idx].append(eos_token_id)
                            result_masks[out_idx].append(1)
                            withobs_result_masks[out_idx].append(1)
                            action_only_masks[out_idx].append(0)
                            tool_metrics["tools/call_limit_reached_count"] += 1

                    elif finish_reason == 'length':
                        if len(curr_inputs[out_idx]) - len(init_inputs[out_idx]) < max_len:
                            next_active_indices.append(out_idx)

                    elif finish_reason == 'stop':  # EOS
                        pass
                
                # execute tool calls
                if any(tool_requests.values()):
                    logger.info(f"Processing tool requests: {sum(len(reqs) for reqs in tool_requests.values())} total requests")
                    futures = {}
                    for tag, requests in tool_requests.items():
                        if not requests:
                            continue
                        logger.debug(f"Processing {len(requests)} requests for tool '{tag}'")
                        tool = self.tools[tag]
                        for req in requests:
                            logger.debug(f"Submitting tool request: tool={tag}, idx={req['index']}, content={req['content']}")
                            future = self.executor.submit(self._execute_tool_with_retry, tool, req["content"])
                            futures[future] = {"index": req["index"], "tag": tag}

                    total_futures = len(futures)
                    completed_futures = 0
                    logger.debug(f"Submitted {total_futures} tool requests for execution")
                    for future in concurrent.futures.as_completed(futures):
                        completed_futures += 1
                        fut_info = futures[future]
                        idx = fut_info["index"]
                        tag = fut_info["tag"]
                        try:
                            result = future.result(timeout=self.tool_timeout)
                            success = result["success"]
                            retry_count = result["retry_count"]
                            execution_time = result["execution_time"]
                            result_text = result["result"]
                            
                            if success:
                                tool_metrics["tools/successful_calls"] += 1
                                success_per_tool[tag] += 1
                                logger.info(f"Tool({tag}) for sample {idx} completed successfully in {execution_time:.2f}s, result length: {len(result_text)}")
                            else:
                                tool_metrics["tools/failed_calls"] += 1
                                result_text = f"Tool({tag}) returned empty output."
                                logger.warning(f"Tool({tag}) for sample {idx} failed after {retry_count} retries, execution time: {execution_time:.2f}s")
                            
                            tool_metrics["tools/total_execution_time"] += execution_time
                            tool_metrics["tools/max_execution_time"] = max(tool_metrics["tools/max_execution_time"], execution_time)
                            tool_metrics["tools/total_retries"] += retry_count
                            tool_metrics["tools/max_retries"] = max(tool_metrics["tools/max_retries"], retry_count)
                            
                            total_time_per_tool[tag] += execution_time
                            
                            if not result_text:
                                result_text = f"Tool({tag}) returned empty output."
                                logger.warning(f"Tool({tag}) for sample {idx} returned empty output, execution time: {execution_time:.2f}s")
                            else:
                                logger.debug(f"Tool({tag}) result: {result_text}")
                                
                        except Exception as e:
                            logger.error(f"Tool({tag}) execution failed for sample {idx}: {e}")
                            result_text = f"Error: Tool({tag}) execution failed with message: {e}"
                            tool_metrics["tools/failed_calls"] += 1
                        
                        logger.debug(f"Tool completion progress: {completed_futures}/{total_futures} ({completed_futures/total_futures*100:.1f}%)")
                        formatted_result = f" <result>\n{result_text}\n</result>"
                        result_tokens = self.tokenizer.encode(formatted_result)
                        logger.debug(f"Result for tool({tag}), sample {idx} tokenized to {len(result_tokens)} tokens")
                        curr_inputs[idx].extend(result_tokens)
                        result_masks[idx].extend([0] * len(result_tokens)) # TODO: add observation mask based on action entropy variance
                        withobs_result_masks[idx].extend([0] * len(result_tokens))
                        action_only_masks[idx].extend([0] * len(result_tokens))

                        mask_end = len(result_masks[idx])
                        mask_start = mask_end - len(result_tokens)
                        observation_token_spans[idx].append((mask_start, mask_end))
                        
                # Filter out samples that have reached max length
                final_active_indices = []
                for idx in next_active_indices:
                    response_len = len(curr_inputs[idx]) - len(init_inputs[idx])
                    if response_len < max_len:
                        final_active_indices.append(idx)
                
                active_indices = final_active_indices

            relative_action_entropy_estimate, _entropy_stat = self._calculate_relative_entropy(action_entropy_estimates) # list of list

            assert len(relative_action_entropy_estimate) == len(observation_token_spans) and len(withobs_result_masks) == len(observation_token_spans), f"mismatch rollout num between result_masks: {len(withobs_result_masks)}, observation_token_spans: {len(observation_token_spans)} and relative_action_entropy_estimate: {len(relative_action_entropy_estimate)}"
            for j in range(len(observation_token_spans)):
                token_spans = observation_token_spans[j]
                relative_action_entropy = relative_action_entropy_estimate[j]

                for _token_span, _relative_action_entropy in zip(token_spans, relative_action_entropy):
                    _token_start, _token_end = _token_span
                    withobs_result_masks[j][_token_start:_token_end] = [_relative_action_entropy] * (_token_end - _token_start)

            # make sure all sequences do not exceed max_len
            for idx in range(len(curr_inputs)):
                response_len = len(curr_inputs[idx]) - len(init_inputs[idx])
                assert response_len == len(result_masks[idx]), f"length mismatch: response_len: {response_len}, result_mask_len: {len(result_masks[idx])}"
                assert response_len == len(withobs_result_masks[idx]), f"length mismatch: response_len: {response_len}, withobs_result_mask_len: {len(withobs_result_masks[idx])}"
                assert response_len == len(action_only_masks[idx]), f"length mismatch: response_len: {response_len}, withobs_result_mask_len: {len(withobs_result_masks[idx])}"
                if response_len > max_len:
                    offset = len(init_inputs[idx])
                    curr_inputs[idx] = curr_inputs[idx][:offset + max_len]
                    result_masks[idx] = result_masks[idx][:max_len]
                    withobs_result_masks[idx] = withobs_result_masks[idx][:max_len]
                    action_only_masks[idx] = action_only_masks[idx][:max_len]

            
            # Collect outputs in order (already laid out as batch_size * num_samples)
            output_sequences = []
            output_result_masks = []
            output_withobs_result_masks = []
            output_action_only_masks = []
            for idx in range(len(curr_inputs)):
                prompt_idx = idx // num_samples
                output_sequences.append(curr_inputs[idx][len(prompt_token_ids_list[prompt_idx]):])
                output_result_masks.append(result_masks[idx])
                output_withobs_result_masks.append(withobs_result_masks[idx])
                output_action_only_masks.append(action_only_masks[idx])

            padded_response_list = []
            padded_result_mask_list = []
            padded_withobs_result_mask_list = []
            padded_action_only_mask_list = []
            for _it, (output_ids, result_mask, withobs_result_mask, action_only_mask) in enumerate(zip(output_sequences, output_result_masks, output_withobs_result_masks, output_action_only_masks)):
                assert len(output_ids) == len(result_mask), f"output_ids: {len(output_ids)}, result_mask: {len(result_mask)}"
                
                response = torch.tensor(output_ids)
                response = pad_sequence_to_length(response, self.config.response_length, self.pad_token_id)
                
                result_mask_tensor = torch.tensor(result_mask)
                result_mask_tensor = pad_sequence_to_length(result_mask_tensor, self.config.response_length, 0)

                withobs_result_mask_tensor = torch.tensor(withobs_result_mask)
                withobs_result_mask_tensor = pad_sequence_to_length(withobs_result_mask_tensor, self.config.response_length, 0)

                action_only_mask_tensor = torch.tensor(action_only_mask)
                action_only_mask_tensor = pad_sequence_to_length(action_only_mask_tensor, self.config.response_length, 0)

                padded_response_list.append(response)
                padded_result_mask_list.append(result_mask_tensor)
                padded_withobs_result_mask_list.append(withobs_result_mask_tensor)
                padded_action_only_mask_list.append(action_only_mask_tensor)
            
            response = torch.stack(padded_response_list, dim=0).to(input_ids.device)
            loss_mask = torch.stack(padded_result_mask_list, dim=0).to(input_ids.device)
            withobs_loss_mask = torch.stack(padded_withobs_result_mask_list, dim=0).to(input_ids.device)
            action_only_mask = torch.stack(padded_action_only_mask_list, dim=0).to(input_ids.device)
            
            non_tensor_batch = deepcopy(prompts.non_tensor_batch)
            if num_samples > 1 and do_sample:
                input_ids = _repeat_interleave(input_ids, num_samples)
                attention_mask = _repeat_interleave(attention_mask, num_samples)
                position_ids = _repeat_interleave(position_ids, num_samples)
                if non_tensor_batch:
                    for key, value in non_tensor_batch.items():
                        if isinstance(value, np.ndarray):
                            non_tensor_batch[key] = np.repeat(value, num_samples, axis=0)
                        elif isinstance(value, list):
                            non_tensor_batch[key] = [item for item in value for _ in range(num_samples)]

            final_batch_size = input_ids.size(0)
            seq = torch.cat([input_ids, response], dim=-1)

            response_length = response.size(1)
            delta_position_id = torch.arange(1, response_length + 1, device=position_ids.device).unsqueeze(0).expand(final_batch_size, -1)

            if position_ids.dim() == 3:  # for RoPE scaling like qwen2vl mrope
                delta_position_id = delta_position_id.view(final_batch_size, 1, -1).expand(final_batch_size, position_ids.size(1), -1)
                response_position_ids = position_ids[..., -1:].expand(-1, position_ids.size(1), -1) + delta_position_id
            else:
                response_position_ids = position_ids[..., -1:] + delta_position_id

            final_position_ids = torch.cat([position_ids, response_position_ids], dim=-1)

            response_attention_mask = get_response_mask(response_id=response, eos_token=eos_token_id, dtype=attention_mask.dtype)
            final_attention_mask = torch.cat((attention_mask, response_attention_mask), dim=-1)

            loss_mask = loss_mask * response_attention_mask # it seems that loss mask doesn't contain the prompt part?
            withobs_entropy_loss_mask = withobs_loss_mask * response_attention_mask
            with_obs_loss_mask = response_attention_mask
            action_only_mask = action_only_mask * response_attention_mask

            if tool_metrics["tools/total_calls"] > 0:
                tool_metrics["tools/avg_execution_time"] = tool_metrics["tools/total_execution_time"] / tool_metrics["tools/total_calls"]
                
            tool_specific_metrics = {}
            for tag in self.tools.keys():
                calls = calls_per_tool[tag]
                if calls > 0:
                    tool_specific_metrics[f"tools/{tag}/calls"] = calls
                    tool_specific_metrics[f"tools/{tag}/avg_time"] = total_time_per_tool[tag] / calls
                    tool_specific_metrics[f"tools/{tag}/success_rate"] = success_per_tool[tag] / calls
                else:
                    tool_specific_metrics[f"tools/{tag}/calls"] = 0
                    tool_specific_metrics[f"tools/{tag}/avg_time"] = 0
                    tool_specific_metrics[f"tools/{tag}/success_rate"] = 0

            batch = TensorDict({
                "prompts": input_ids,
                "responses": response,
                "input_ids": seq,
                "attention_mask": final_attention_mask,
                "loss_mask": loss_mask,
                "with_obs_loss_mask": with_obs_loss_mask,
                "withobs_entropy_loss_mask": withobs_entropy_loss_mask,
                "action_only_mask": action_only_mask,
                "position_ids": final_position_ids,
            }, batch_size=final_batch_size)

        if vllm_version in ('0.5.4', '0.6.3') and self.config.free_cache_engine:
            self.inference_engine.free_cache_engine()
            
        all_metrics = {**tool_metrics, **tool_specific_metrics}
        all_metrics["observation/average_entropy_weight"] = mean_nonzero(withobs_entropy_loss_mask - loss_mask) # 1222 fix bug, ignore the action part. 1223 fix bug, mimus loss mask
        
        meta_info = deepcopy(prompts.meta_info) if prompts.meta_info else {}
        meta_info["metrics"] = all_metrics

        data_proto = DataProto(batch=batch, non_tensor_batch=non_tensor_batch, meta_info=meta_info)

        return data_proto