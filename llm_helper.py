"""
Function for generate action candidates using llm module

replace your own llm module

Using:
ollama
"""

import re
import ollama

class LLMHelper:
    def __init__(self, model='llama3.2:3b'):
        self.model = model

    def generate_action(self, agent_name, state_info, allowed_actions_str):
      
        prompt = f"""
You are an intelligent AI agent responsible for workflow task scheduling in a hybrid cloud environment.

Environment Description:
- There are n virtual machines (VMs), the current vm with the following attributes:
  • id: VM identifier (1 to n)
  • speed: execution speed of the VM
  • cost: hourly rental price
  • type: 0 for private cloud, 1 for public cloud
  • status: 0 if idle, 1 if currently executing a task

- A workflow contains m tasks. Each task has the following attributes:
  • id: task identifier (1 to m)
  • status: 0 if some predecessor tasks are unfinished (not schedulable), 1 if all predecessors are complete (schedulable)
  • workload: task length (in abstract units)

Key Computation Formulas:
- Task execution time = workload / VM speed
- Task execution cost = execution time × VM cost per hour
- Workflow completion time = the maximum finish time across all tasks
- Workflow cost = sum of costs for executing all tasks across VMs

State Representation:
The current environment state is provided via two matrices:

- `task_state` is a list of m 4-tuples, each representing:
  • is_done: 1 if the task is finished, 0 otherwise
  • is_can_execute: 1 if the task is schedulable, 0 otherwise
  • running_time: task workload
  • arrival_time: time the task has arrived

- `vm_state` is a list of n 1-tuples, each representing:
  • vm_available_time: the earliest time when the VM will be idle

Optimization Goal:
Your objective is to minimize both the task execution time and task execution cost.

Action Constraints:
- You must select one task strictly from the following allowed set:
  • allowed_actions = [{allowed_actions_str}]
- Do NOT select any task outside this set.

Given the current environment state:
{state_info}

Which task should {agent_name} select for scheduling to get the optimal performance?

Please respond strictly with the format:  
"{agent_name} should select Task_X"
        """

        try:
            response = ollama.chat(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                stream=False
            )
            return response['message']['content'].strip()
        except Exception as e:
            print(f"[LLM ERROR] {e}")
            return ""

    def parse_action(self, llm_output, allowed_actions):
     
        match = re.search(r'Task_(\d+)', llm_output)
        if match:
            action_id = int(match.group(1))
            if action_id in allowed_actions:
                return action_id
        return None
