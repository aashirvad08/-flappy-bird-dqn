import flappy_bird_gymnasium
import gymnasium as gym
import torch
from dqn import DQN
from experience_replay import ReplayMemory
import itertools
import yaml
import torch.nn as nn
import random
import torch.optim as optim
import argparse
import os
from collections import deque

# This net is tiny (12 -> 256 -> 2), so accelerator kernel-launch overhead
# costs more than the compute it saves: MPS measured ~2.4x slower than CPU
# here. Set FLAPPY_DEVICE=mps/cuda to override if you scale the net up.
device=os.environ.get("FLAPPY_DEVICE","cpu")

RUNS_DIR="runs"
os.makedirs(RUNS_DIR,exist_ok=True)

class Agent:
    def __init__(self,param_set):
        self.param_set=param_set
        with open("parameters.yaml","r") as f:
            all_param_set=yaml.safe_load(f)
            params=all_param_set[param_set]
        self.alpha=params["alpha"]
        self.gamma=params["gamma"]
        self.epsilon_init=params["epsilon_init"]
        self.epsilon_min=params["epsilon_min"]
        self.epsilon_decay=params["epsilon_decay"]
        self.replay_memory_size=params["replay_memory_size"]
        self.mini_batch_size=params["mini_batch_size"]
        self.network_sync_rate=params["network_sync_rate"]
        self.reward_threshold=params["reward_threshold"]
        self.min_replay_size=params.get("min_replay_size",1000)
        self.enable_double_dqn=params.get("enable_double_dqn",True)
        self.explore_flap_prob=params.get("explore_flap_prob",0.11)
        # MSE, not Huber: with +0.1/step alive and gamma=0.99 the targets run
        # to ~0.1/(1-0.99)=10+, far past SmoothL1's delta=1, so Huber degrades
        # to L1 and fits those magnitudes very slowly. Gradient clipping in
        # optimize() provides the stability instead.
        self.loss_fn=nn.MSELoss()
        self.optimizer=None

        self.LOG_FILE=os.path.join(RUNS_DIR,f"{self.param_set}.log")
        self.MODEL_FILE=os.path.join(RUNS_DIR,f"{self.param_set}.pt")
        self.RESUME_MODEL_FILE="flappybirdv0_backup.pt"


    def run(self,is_training=True,render=False):
        # use_lidar=False -> 12 normalized features instead of 180 lidar rays.
        # The lidar path also adds a -0.5 penalty whenever any ray is near an
        # obstacle, which punishes the bird for flying through a pipe gap.
        env = gym.make("FlappyBird-v0", render_mode="human" if render else None, use_lidar=False)
        num_states=env.observation_space.shape[0]
        num_actions=env.action_space.n
        policy_dqn=DQN(num_states,num_actions).to(device)

        if is_training:
            memory=ReplayMemory(self.replay_memory_size)

            resumed=os.path.exists(self.RESUME_MODEL_FILE)
            if resumed:
                policy_dqn.load_state_dict(torch.load(self.RESUME_MODEL_FILE,map_location=device))
                print("Loaded flappybirdv0_backup.pt")
            # A resumed policy is already good, so re-running the full
            # exploration schedule would just vandalise it. Only anneal from
            # epsilon_init when starting from random weights.
            epsilon=self.epsilon_min if resumed else self.epsilon_init
            target_dqn=DQN(num_states,num_actions).to(device)
            target_dqn.load_state_dict(policy_dqn.state_dict())
            steps=0
            self.optimizer=optim.Adam(policy_dqn.parameters(),lr=self.alpha)
            best_score=-1
            best_mean_reward=float("-inf")
            recent_rewards=deque([],maxlen=100)
            recent_scores=deque([],maxlen=100)

        else:
            #Best Policy load
            policy_dqn.load_state_dict(torch.load(self.MODEL_FILE,map_location=device))
            policy_dqn.eval()

        for episode in itertools.count():
            state, _ = env.reset()
            state=torch.tensor(state,dtype=torch.float,device=device)
            episode_reward=0
            episode_score=0
            terminated=False
            truncated=False
            while (not terminated and not truncated and episode_reward<self.reward_threshold):
                if is_training and random.random()<epsilon:
                    # Explore, but not uniformly. A flap sets vel_y=-9 against
                    # +1 gravity, so hovering needs a flap roughly 1 step in 9.
                    # action_space.sample() flaps 50% of the time (~4.5x too
                    # much), which pins the bird to the ceiling and fills the
                    # replay buffer with trajectories that never reach a pipe.
                    action = 1 if random.random()<self.explore_flap_prob else 0
                    action=torch.tensor(action,dtype=torch.long,device=device)
                else:
                    with torch.no_grad():
                        action=policy_dqn(state.unsqueeze(dim=0)).squeeze().argmax() #Exploit

                # Processing: terminated => Done
                next_state, reward, terminated, truncated, info = env.step(action.item())
                episode_score=info.get("score",episode_score)
                reward=torch.tensor(reward,dtype=torch.float,device=device)
                next_state=torch.tensor(next_state,dtype=torch.float,device=device)
                episode_reward+=reward.item()

                if is_training:
                    memory.append((state,action,next_state,reward,terminated))
                    steps+=1

                    # One gradient step per env step. This used to sit outside
                    # the episode loop, so the net saw ~1 update per episode.
                    if len(memory)>=self.min_replay_size:
                        mini_batch=memory.sample(self.mini_batch_size)
                        self.optimize(mini_batch,policy_dqn,target_dqn)

                        # decay per step, not per episode
                        epsilon=max(epsilon*self.epsilon_decay,self.epsilon_min)

                        if steps>=self.network_sync_rate:
                            target_dqn.load_state_dict(policy_dqn.state_dict())
                            steps=0
                state=next_state

            if is_training:
                recent_rewards.append(episode_reward)
                recent_scores.append(episode_score)
                mean_reward=sum(recent_rewards)/len(recent_rewards)
                mean_score=sum(recent_scores)/len(recent_scores)
                print(f"episode={episode+1} score={episode_score} reward={episode_reward:.1f} "
                      f"mean100_score={mean_score:.2f} mean100_reward={mean_reward:.1f} epsilon={epsilon:.3f}")

                # Save on a new best score early on, then on a rolling-mean
                # improvement so we keep a genuinely good policy and not a
                # single lucky episode.
                save=False
                if episode_score>best_score:
                    best_score=episode_score
                    log_msg=f"best score={episode_score} at episode={episode+1} (reward={episode_reward:.1f})"
                    save=True
                elif len(recent_rewards)==recent_rewards.maxlen and mean_reward>best_mean_reward:
                    best_mean_reward=mean_reward
                    log_msg=f"best mean100 reward={mean_reward:.1f} at episode={episode+1} (mean score={mean_score:.2f})"
                    save=True
                if save:
                    with open(self.LOG_FILE,"a") as f:
                        f.write(log_msg+"\n")
                    torch.save(policy_dqn.state_dict(),self.MODEL_FILE)
            else:
                print(f"episode={episode+1} score={episode_score} reward={episode_reward:.1f}")
    #env.close() cause we will manually stop
    
    def optimize(self,mini_batch,policy_dqn,target_dqn):
        # get batch of experiences
        states, actions, next_states, rewards, terminations = zip(*mini_batch)

        states = torch.stack(states)
        actions = torch.stack(actions)
        next_states = torch.stack(next_states)
        rewards = torch.stack(rewards)
        terminations = torch.tensor(terminations).float().to(device)

        # calculate target Q-values - if terminations=true => zero
        with torch.no_grad():
            if self.enable_double_dqn:
                # Double DQN: policy net picks the action, target net scores it.
                # Plain DQN takes a max over the target net's own estimates,
                # which compounds its overestimation error and stalls the
                # policy out at the first pipe.
                best_actions = policy_dqn(next_states).argmax(dim=1)
                next_q = target_dqn(next_states).gather(dim=1, index=best_actions.unsqueeze(dim=1)).squeeze()
            else:
                next_q = target_dqn(next_states).max(dim=1)[0]
            target_q = rewards + (1-terminations) * self.gamma * next_q

            
        # calculate y_pred i.e. Q-value from current policy
        current_q = policy_dqn(states).gather(dim=1, index=actions.unsqueeze(dim=1)).squeeze()

        # compute loss
        loss = self.loss_fn(current_q, target_q)

        # optimize model
        self.optimizer.zero_grad()
        loss.backward()
        # keep a single bad batch from blowing up the weights
        nn.utils.clip_grad_norm_(policy_dqn.parameters(),10.0)
        self.optimizer.step()

if __name__=="__main__":
    # Parse command line inputs
    parser = argparse.ArgumentParser(description='Train or test model.')
    parser.add_argument('hyperparameters', help='')
    parser.add_argument('--train', help='Training mode', action='store_true')
    args = parser.parse_args()

    dql = Agent(param_set=args.hyperparameters)

    if args.train:
        dql.run(is_training=True)
    else:
        dql.run(is_training=False, render=True)