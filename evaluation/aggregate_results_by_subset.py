import os
import re
import json
import pickle
import argparse
import numpy as np
from datetime import datetime

parser = argparse.ArgumentParser()
parser.add_argument("--output-dir", type=str, required=True)
parser.add_argument("--dataset-name", type=str, required=True)
parser.add_argument("--turn", type=int, default=1)

args = parser.parse_args()

output_path = os.path.join(args.output_dir, args.dataset_name, f"{args.dataset_name}_output_{args.turn}_metrics.json")
question2type_map_path = f"data/{args.dataset_name}/question2type.pkl"

with open(output_path, 'r') as f:
    data_list = json.load(f)

with open(question2type_map_path, 'rb') as f:
    question2type = pickle.load(f)


typelist = set(question2type.values())
agg_result_dict = {}

unique_data_list = []
has_question_set = set()
for _data in data_list:
    if _data['input'] not in has_question_set:
        unique_data_list.append(_data)
        has_question_set.add(_data['input'])

overall_metrics = {
    'em': np.mean([item['metrics']['em'] for item in unique_data_list]),
    'acc': np.mean([item['metrics']['acc'] for item in unique_data_list]),
    'f1': np.mean([item['metrics']['f1'] for item in unique_data_list]),
    'math_equal': np.mean([item['metrics']['math_equal'] for item in unique_data_list]),
    'num_valid_answer': np.sum([item['metrics']['is_valid_answer'] for item in unique_data_list]),
    'total_answer': len(unique_data_list),
    "tool_call": np.mean([item['metrics']['tool_counts'] for item in unique_data_list]),
    "average_python_calls": np.mean([item['metrics']['python_calls'] for item in unique_data_list]),
    "average_search_calls": np.mean([item['metrics']['search_calls'] for item in unique_data_list]),
    "llm_equal": np.mean([item['metrics']['llm_equal'] for item in unique_data_list]),
    'datetime': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
}
agg_result_dict['overall'] = overall_metrics

for _type in typelist:
    _type = str(_type)
    # filter results with _type
    subset_data_list = []

    for _data in unique_data_list:
        current_input = _data['input']
        if current_input.startswith("Question:"):
            # Use regex to extract the question
            match = re.search(r"Question:\s*(.*?)\s*\nDocuments:", current_input, re.DOTALL)
            if match:
                current_input = match.group(1)
                # print("Extracted question:", current_input)
            else:
                print("No question found")


        if str(question2type[current_input]) == _type:
            subset_data_list.append(_data)


    subset_metrics = {
        'em': np.mean([item['metrics']['em'] for item in subset_data_list]),
        'acc': np.mean([item['metrics']['acc'] for item in subset_data_list]),
        'f1': np.mean([item['metrics']['f1'] for item in subset_data_list]),
        'math_equal': np.mean([item['metrics']['math_equal'] for item in subset_data_list]),
        'num_valid_answer': np.sum([item['metrics']['is_valid_answer'] for item in subset_data_list]),
        'total_answer': len(subset_data_list),
        "tool_call": np.mean([item['metrics']['tool_counts'] for item in subset_data_list]),
        "average_python_calls": np.mean([item['metrics']['python_calls'] for item in subset_data_list]),
        "average_search_calls": np.mean([item['metrics']['search_calls'] for item in subset_data_list]),
        "llm_equal": np.mean([item['metrics']['llm_equal'] for item in subset_data_list]),
        'datetime': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    agg_result_dict[_type] = subset_metrics





def json_default(obj):
    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError

save_path = os.path.join(args.output_dir, args.dataset_name, f"{args.dataset_name}_output_{args.turn}_metrics_subset_overall.json")
with open(save_path, 'w', encoding='utf-8') as f:
    print(f"saving aggregated results to: {save_path}")
    # print(agg_result_dict)
    json.dump(agg_result_dict, f, default=json_default, indent=4)