#Απλα τρέχει τον αποθηκευμένο κώδικα
from freeway import DQNfreeway
from model2 import DQNAgent

env = DQNfreeway(render_mode="human")

state_dim = (1, 84, 84)  # Για CNN
action_dim = env.action_space.n

agent = DQNAgent(state_dim, action_dim)
agent.load("freeway_dqn.pt")
agent.epsilon = 0.0

num_episodes = 5




for episode in range(num_episodes):
    state = env.reset()
    done = False
    total_reward = 0

    while not done:
        action = agent.select_action(state)  # state είναι [1, 1, 84, 84] tensor
        next_state, reward, done, _ = env.step(action)

        state = next_state
        total_reward += reward.item()

    print(f"Episode {episode + 1} - Total Reward: {total_reward:.2f}")

env.close()
