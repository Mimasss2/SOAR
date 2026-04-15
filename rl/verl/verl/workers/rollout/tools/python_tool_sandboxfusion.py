import ast
import subprocess
from typing import Tuple
import asyncio
import requests

from verl.workers.agent.tools.base_tool import BaseTool
import json


class PythonTool(BaseTool):
    """Python code execution tool, using local conda environment"""
    
    def __init__(self, conda_path: str, conda_env: str, sandbox_url: str = None):
        """
        Initialize Python tool
        
        Args:
            conda_path: conda installation path
            conda_env: conda environment name
        """
        # self.conda_path = conda_path
        # self.conda_env = conda_env
        # self.python_path = f"{conda_path}/envs/{conda_env}/bin/python"
        self.sandbox_url = sandbox_url 
        
        assert self.sandbox_url is not None, "sandbox_url is None!"
        print(f"using sandboxfusion from: {self.sandbox_url}")

    @property
    def name(self) -> str:
        return "python_interpreter"
    
    @property
    def trigger_tag(self) -> str:
        return "python"
    
    def execute(self, code: str, timeout: int = 120) -> str:
        """Execute Python code and return result"""
        result, report = self._run_code(code, timeout)

        # print(result, report)
        
        if report == "Done":
            return result
        else:
            return report
    
    def _run_code(self, code: str, timeout: int,) -> Tuple[str, str]:
        """Run Python code in sandboxfusion and return result and status"""
        # 处理交互式代码
        code = self._preprocess_code(code)

        try:
            response = requests.post(
                self.sandbox_url,
                json={
                    'code': code,
                    'language': 'python',
                    'run_timeout': timeout,
                    'compile_timeout': timeout,
                    'stdin': '',
                    'files': {},
                    'fetch_files': []
                },
                timeout=timeout + timeout + 10  # HTTP timeout buffer
            )
            
            response.raise_for_status()
            result = response.json()
            print(result)
            if result is None:
                return "", "Done"
            
            # Check top-level status
            if result.get('status') == 'SandboxError':
                return "", "Done"
            elif result.get('status') == 'Failed':
                return result['run_result']['stderr'], "Done"
            
            # Check compile errors
            compile_result = result.get('compile_result', {})
            if compile_result.get('return_code', 0) != 0:
                compile_error = compile_result.get('stderr', '').strip()
                return "", compile_error or 'Compilation failed'
            
            # Check run result
            run_result = result.get('run_result', {})
            
            if run_result.get('return_code') == 0:
                return run_result.get('stdout', '').strip(), "Done"
            else:
                stderr = run_result.get('stderr', '').strip()
                return "", stderr or f"Exit code: {run_result.get('return_code')}"
            
        except requests.Timeout:
            return "", f"Execution timeout (超过 {timeout} 秒）"
        
        except requests.HTTPError as e:
            return "", f"API error ({e.response.status_code})"
        
        except requests.RequestException as e:
            return "", ""
        
        except Exception as e:
            return "", f"Execution exception: {str(e)}"
    
    
    def _preprocess_code(self, code: str) -> str:
        """
        Preprocess Python code, process interactive code
        Convert the last expression to a print statement (if not print)
        """
        try:
            tree = ast.parse(code)
            if tree.body:
                last_expr = tree.body[-1]
                if isinstance(last_expr, ast.Expr):
                    # Only convert when the last expression is not a print call
                    if not (isinstance(last_expr.value, ast.Call) 
                            and isinstance(last_expr.value.func, ast.Name) 
                            and last_expr.value.func.id == 'print'):
                        print_call = ast.Expr(
                            value=ast.Call(
                                func=ast.Name(id='print', ctx=ast.Load()),
                                args=[last_expr.value],
                                keywords=[]
                            )
                        )
                        tree.body[-1] = print_call
                        code = ast.unparse(tree)
        except:
            pass  # Keep the original code unchanged
        
        return code

def _test():
    batch_code = [
        """# Define the dimensions of the rectangles\nhorizontal_width = 5\nhorizontal_length = 3\nvertical_width = 5\nvertical_length = 3\n\n# Overlap of the vertical rectangle on both sides of the horizontal rectangle\noverlap = 1.5\n\n# The width of the resulting T shape\nresulting_width = horizontal_width - 2 * overlap\n\n# The resulting height of the T shape is the same as the length of the horizontal rectangle\nresulting_height = horizontal_length\n\n# Calculate the perimeter of the resulting T shape\n# The perimeter is the sum of all the outer edges\nperimeter = 2 * (resulting_height + resulting_width) - 2 * vertical_length\n\nprint(perimeter)\n
        """,
        """# Dimensions of the rectangles\nlength_horizontal = 3\nwidth_horizontal = 5\nlength_vertical = 3\nwidth_vertical = 5\noverlap = 1.5\n\n# Calculate the total length of the T shape\ntotal_length = length_horizontal + length_vertical - overlap * 2\n\n# The width of the T shape is the same as the width of the horizontal rectangle\nwidth_T = width_horizontal\n\n# Calculate the perimeter of the T shape\nperimeter_T = 2 * (total_length + width_T)\nprint(perimeter_T)""",
        """import time
while True:
    time.sleep(10)
    print("sleep 10 seconds")""",
    ]
    
    async def run_test():
        # Create Python tool instance
        python_tool = PythonTool(
            conda_path="/workspace/ceph_40045/greysli/miniconda",  # Please modify according to the actual conda installation path
            conda_env="arpo-rl",              # Please modify according to the actual environment name
            sandbox_url='http://9.218.60.55:8080/run_code'
            # max_concurrent=64
        )
        
        # Execute each code snippet
        for i, code in enumerate(batch_code):
            print(f"\n--- execute code snippet {i+1} ---")
            result = python_tool.execute(code, timeout=30)
            print(f"Result:\n{result}")
    
    # Run test
    asyncio.run(run_test())

if __name__ == "__main__":
    _test()


