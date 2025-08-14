#Εκπαίδευση double dqn
from freeway import DQNfreeway
from model2 import DQNAgent
import matplotlib.pyplot as plt
import numpy as np
import torch

env = DQNfreeway(render_mode="rgb_array")

state_shape = (1, 84, 84)  # Image shape for CNN
action_dim = env.action_space.n

agent = DQNAgent(state_shape, action_dim)

num_episodes = 300
batch_size = 32
target_update_freq = 20

rewards_per_episode = []

for episode in range(num_episodes):
    state = env.reset()  # tensor shape: [1, 1, 84, 84]
    total_reward = 0
    done = False

    while not done:
        action = agent.select_action(state)
        next_state, reward, done, _ = env.step(action)

        agent.store_experience(state.clone(), action, reward.item(), next_state.clone(), done.item())
        agent.train(batch_size)

        state = next_state
        total_reward += reward.item()

    agent.decay_epsilon()

    if episode % target_update_freq == 0:
        agent.update_target_network()

    if episode % 50 == 0:
        agent.save("freeway_dqn.pt")
        print("Model saved.")

    print(f"Episode {episode}, Total Reward: {total_reward:.2f}, Epsilon: {agent.epsilon:.3f}")
    rewards_per_episode.append(total_reward)


plt.figure(figsize=(10, 5))
plt.plot(rewards_per_episode, label='Total Reward per Episode')
plt.xlabel('Episode')
plt.ylabel('Total Reward')
plt.title('DQN Freeway - Reward over Episodes')
plt.legend()
plt.grid(True)
plt.show()


def moving_average(data, window=10):
    return np.convolve(data, np.ones(window)/window, mode='valid')

plt.figure(figsize=(10, 5))
plt.plot(rewards_per_episode, alpha=0.3, label='Raw Reward')
plt.plot(moving_average(rewards_per_episode, 10), label='Moving Average (10)')
plt.xlabel('Episode')
plt.ylabel('Reward')
plt.title('Smoothed Reward over Episodes')
plt.legend()
plt.grid(True)
plt.show()