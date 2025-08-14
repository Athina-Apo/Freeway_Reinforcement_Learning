#Εκπαίδευση απλου qdn
from freeway import DQNfreeway
from model import DQNAgent
import matplotlib.pyplot as plt
import numpy as np

# Δημιουργία περιβάλλοντος
env = DQNfreeway(render_mode="rgb_array")

# Παράμετροι κατάστασης και ενεργειών
state_shape = (1, 84, 84)  # Εικόνα 84x84 με 1 κανάλι
action_dim = env.action_space.n

# Δημιουργία agent
agent = DQNAgent(state_shape, action_dim)

# Παράμετροι εκπαίδευσης
num_episodes = 300
batch_size = 32
rewards_per_episode = []

# Βρόχος εκπαίδευσης
for episode in range(num_episodes):
    state = env.reset()  # Επιστρέφει torch tensor [1, 1, 84, 84]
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

    if episode % 50 == 0:
        agent.save("freeway_dqn.pt")
        print("Model saved.")

    print(f"Episode {episode}, Total Reward: {total_reward:.2f}, Epsilon: {agent.epsilon:.3f}")
    rewards_per_episode.append(total_reward)

# Γράφημα ανταμοιβών
plt.figure(figsize=(10, 5))
plt.plot(rewards_per_episode, label='Total Reward per Episode')
plt.xlabel('Episode')
plt.ylabel('Total Reward')
plt.title('DQN on Freeway')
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