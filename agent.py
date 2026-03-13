"""
Function for building agents
Actually, agents could have different networks.
However, for simplifying, all networks are built by the same structure and parameters (fc1 and fc2).
Only learning rates are given by two different variables (alpha and beta).
Using:
numpy: 1.22.4
pytroch: 1.12.0
"""
import copy

import numpy as np
import torch as T
from noise import OUNoise
from networks import ActorNetwork, CriticNetwork
from parameter import args
from networks import HeteroGATLayer
from llm_helper import LLMHelper

class Agent:
    def __init__(self, embedding_dim, actor_dims, critic_dims, n_actions, n_agents, agent_idx, chkpt_dir,
                alpha, beta, fc1_actor, fc2_actor, fc1_critic,fc2_critic, gamma, tau):   
        """
        :param actor_dims: number of dimensions for the actor
        :param critic_dims: number of dimensions for the critic
        :param n_actions: number of actions
        :param n_agents: number of agents
        :param agent_idx: agent index
        :param chkpt_dir: check point directory
        :param alpha: learning rate of actor (target) network, default value is 0.01
        :param beta: learning rate of critic (target) network, default value is 0.01
        :param fc1: number of dimensions for first layer, default value is 128
        :param fc2: number of dimensions for second layer, default value is 64
        :param gamma: discount factor, default value is 0.99
        :param tau: tau of soft target updating,  default value is 0.01
        """
        self.gamma = gamma
        self.tau = tau
        self.n_actions = n_actions
        self.agent_name = 'agent_%s' % agent_idx
        self.critic_loss = []
        self.actor_loss = []
        self.llm_helper = LLMHelper()


        self.gnn = HeteroGATLayer(args.task_num, 8, 5, embedding_dim, num_heads=1, dropout=0.1).to("cuda:0")# 

        self.actor = ActorNetwork(alpha, actor_dims, fc1_actor, fc2_actor, n_actions, 
                                  chkpt_dir=chkpt_dir,  name=self.agent_name+'_actor')
        self.critic = CriticNetwork(beta, critic_dims, fc1_critic,fc2_critic, n_agents, n_actions,
                                    chkpt_dir=chkpt_dir, name=self.agent_name+'_critic')
        self.target_actor = ActorNetwork(alpha, actor_dims, fc1_actor, fc2_actor, n_actions,
                                         chkpt_dir=chkpt_dir, name=self.agent_name+'_target_actor')
        self.target_critic = CriticNetwork(beta, critic_dims, fc1_critic,fc2_critic, n_agents, n_actions,
                                           chkpt_dir=chkpt_dir, name=self.agent_name+'_target_critic')

        self.update_network_parameters(tau=1)
        self.exploration_noise = OUNoise(self.n_actions,  mu=0, theta=0.1, sigma=0.1)

    def reset_noise(self):
        """
        Re-initialize the random process when an episode ends
        :return:
        """
        self.exploration_noise.reset()

    def choose_action(self, task_state, vm_state, combined_state, allowed_actions, exploration, n_l, epsilon_pro):
        device = self.actor.device
        allowed_actions = np.array(allowed_actions)
        print('allowed_actions', allowed_actions)
        if len(allowed_actions) == 0:
            return -1

        if exploration:
       
            if np.random.uniform() > epsilon_pro:  
                if np.random.rand() < 0.9: # 
                    task_state_str = "\n".join(["[" + ", ".join([f"{v:.2f}" for v in row.tolist()]) + "]" for row in task_state])
                    vm_state_str = "\n".join(["[" + ", ".join([f"{v:.2f}" for v in row.tolist()]) + "]" for row in vm_state])
                    state_info = task_state_str + "\n\n" + vm_state_str

                    m = task_state.shape[0]
                    n = vm_state.shape[0]
                    prompt_text = f"Task State:\n{task_state_str}\n\nVM State:\n{vm_state_str}"
                    allowed_actions_str = ", ".join(map(str, allowed_actions))
                    llm_output = self.llm_helper.generate_action(self.agent_name, prompt_text, allowed_actions_str)
                    a_llm = self.llm_helper.parse_action(llm_output, allowed_actions)
                    print('llm_output:', llm_output)  # 
                    print('a_llm:', a_llm)
                    action = a_llm if a_llm is not None else np.random.choice(allowed_actions)
                else:
                   
                    action = np.random.choice(allowed_actions)
            else:
                with T.no_grad():
                    actions = self.actor.forward(combined_state)
                    actions = actions.flatten().cpu().numpy()
                    allowed = np.zeros(args.task_num)
                    allowed_actions = np.array(allowed_actions)
                    allowed[allowed_actions] = actions[allowed_actions]
                    allowed[allowed == 0] = -np.inf
                    action = np.argmax(allowed)

        else:
     
            with T.no_grad():
                actions = self.actor.forward(combined_state)
                actions = actions.flatten().cpu().numpy()
                allowed = np.zeros(args.task_num)
                allowed_actions = np.array(allowed_actions)
                allowed[allowed_actions] = actions[allowed_actions]
                allowed[allowed == 0] = -np.inf
                action = np.argmax(allowed)

        return action

    def update_network_parameters(self, tau=None):
        """
        soft update target network via current network
        :param tau: tau of soft target updating
        :return:
        """
        if tau is None:
            tau = self.tau
        # actor part
        target_actor_params = self.target_actor.named_parameters()
        actor_params = self.actor.named_parameters()

        target_actor_state_dict = dict(target_actor_params)
        actor_state_dict = dict(actor_params)
        for name in actor_state_dict:
            actor_state_dict[name] = tau*actor_state_dict[name].clone() + \
                    (1-tau)*target_actor_state_dict[name].clone()

        self.target_actor.load_state_dict(actor_state_dict)
        # self.target_actor.load_state_dict(actor_state_dict, strict=False)
        # critic part (similar with actor part)
        target_critic_params = self.target_critic.named_parameters()
        critic_params = self.critic.named_parameters()

        target_critic_state_dict = dict(target_critic_params)
        critic_state_dict = dict(critic_params)
        for name in critic_state_dict:
            critic_state_dict[name] = tau*critic_state_dict[name].clone() + \
                    (1-tau)*target_critic_state_dict[name].clone()

        self.target_critic.load_state_dict(critic_state_dict)
        # self.target_critic.load_state_dict(critic_state_dict, strict=False)

    def save_models(self):
        self.actor.save_checkpoint()
        self.target_actor.save_checkpoint()
        self.critic.save_checkpoint()
        self.target_critic.save_checkpoint()

    def load_models(self):
        self.actor.load_checkpoint()
        self.target_actor.load_checkpoint()
        self.critic.load_checkpoint()
        self.target_critic.load_checkpoint()
