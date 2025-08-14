import gym
import numpy as np
from PIL import Image
import torch


class DQNfreeway(gym.Wrapper):
    def __init__(self, repeat=4, render_mode='rgb_array'):
        env = gym.make("ALE/Freeway-v5", render_mode=render_mode)
        super(DQNfreeway, self).__init__(env)

        self.image_shape = (84, 84)
        self.repeat = repeat
        self.frame_buffer = []

        self.last_y = None
        self.last_collisions = None

    def step(self, action):
        total_reward = 0
        done = False

        for _ in range(self.repeat):
            observation, reward, done, truncated, info = self.env.step(action)
            total_reward += reward
            self.frame_buffer.append(observation)

            if done:
                break

        # Max-pool τις τελευταίες 2 εικόνες
        max_frame = np.max(self.frame_buffer[-2:], axis=0)
        max_frame = self.process_observation(max_frame)

        # --- Collision detection from RAM ---
        ram = self.env.unwrapped.ale.getRAM()
        collisions = ram[74]  # Σύγκρουση με αυτοκίνητο

        collision_diff = collisions - self.last_collisions
        if collision_diff > 0:
            total_reward += -0.5 * collision_diff

        # Ενημέρωση για το επόμενο step
        self.last_collisions = collisions

        total_reward = torch.tensor(total_reward).view(1, -1).float()
        done = torch.tensor(done).view(1, -1)

        return max_frame, total_reward, done, info

    def reset(self):
        self.frame_buffer = []
        self.last_collisions = 0  # Reset collision counter

        observation, _ = self.env.reset()
        observation = self.process_observation(observation)

        return observation

    def process_observation(self, observation):
        img = Image.fromarray(observation)
        img = img.resize(self.image_shape)
        img = img.convert("L")
        img = np.array(img, dtype=np.uint8)
        img = torch.from_numpy(img).unsqueeze(0).unsqueeze(0).float() / 255.0  # [1, 1, 84, 84]
        return img
