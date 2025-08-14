#Εκπαίδευση duelling DQN
from freeway_reward_shaping import DQNfreeway
from model3 import DQNAgent
import matplotlib.pyplot as plt
import numpy as np

# Δημιουργία του περιβάλλοντος
env = DQNfreeway(render_mode="rgb_array")

# Διαστάσεις κατάστασης και actions
state_shape = (1, 84, 84)
action_dim = env.action_space.n

# Δημιουργία του agent με Dueling DQN
agent = DQNAgent(state_shape, action_dim)

# Παράμετροι εκπαίδευσης
num_episodes = 300
batch_size = 32
rewards_per_episode = []

# Εκπαίδευση
for episode in range(num_episodes):
    state = env.reset()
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

    # Καταγραφή ανταμοιβής επεισοδίου
    rewards_per_episode.append(total_reward)

    # Αποθήκευση του μοντέλου κάθε 50 επεισόδια
    if episode % 50 == 0:
        agent.save("dueling_freeway_dqn.pt")
        print("Model saved.")

    print(f"Episode {episode}, Total Reward: {total_reward:.2f}, Epsilon: {agent.epsilon:.3f}")

# ====== Τέλος εκπαίδευσης: Σχεδίαση γραφημάτων ======

# Raw reward
plt.figure(figsize=(10, 5))
plt.plot(rewards_per_episode, label='Total Reward per Episode')
plt.xlabel('Episode')
plt.ylabel('Total Reward')
plt.title('Dueling DQN on Freeway - Total Rewards')
plt.legend()
plt.grid(True)
plt.show()

# Moving average reward
def moving_average(data, window=10):
    return np.convolve(data, np.ones(window) / window, mode='valid')

plt.figure(figsize=(10, 5))
plt.plot(rewards_per_episode, alpha=0.3, label='Raw Reward')
plt.plot(moving_average(rewards_per_episode, 10), label='Moving Average (10 episodes)')
plt.xlabel('Episode')
plt.ylabel('Reward')
plt.title('Smoothed Reward over Episodes')
plt.legend()
plt.grid(True)
plt.show()
