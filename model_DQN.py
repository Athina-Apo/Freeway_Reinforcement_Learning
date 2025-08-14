import torch
import torch.nn as nn
import torch.optim as optim
import random
from collections import deque


#Το αρχικό νευρωνικό
class DQN(nn.Module):
    def __init__(self, output_dim):
        super(DQN, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
        )
        self.fc = nn.Sequential(
            nn.Linear(3136, 512),
            nn.ReLU(),
            nn.Linear(512, output_dim)
        )

    def forward(self, x):
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)


#Ενα νευρωνικό που χρησιμοποιήσα στο τέλος για συγκριση
"""

def get_conv_output_shape(model, input_shape):
    with torch.no_grad():
        dummy_input = torch.zeros(1, *input_shape)
        output = model(dummy_input)
        return int(torch.prod(torch.tensor(output.shape)))


class DQN(nn.Module):
    def __init__(self, output_dim, input_shape=(1, 84, 84)):
        super(DQN, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=1),
            nn.ReLU(),
        )
        conv_output_size = get_conv_output_shape(self.conv, input_shape)
        self.fc = nn.Sequential(
            nn.Linear(conv_output_size, 256),
            nn.ReLU(),
            nn.Linear(256, output_dim)
        )

    def forward(self, x):
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)
"""

class DQNAgent:
    def __init__(self, state_dim, action_dim, lr=1e-3, gamma=0.99, epsilon=1.0, epsilon_min=0.01, epsilon_decay=0.995):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")#Τελικά τα ετρεξα απλά σε laptop

        # Ορισμός του policy network
        self.policy_net = DQN(output_dim=action_dim).to(self.device)

        # Βελτιστοποιητής και συνάρτηση κόστους
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.criterion = nn.SmoothL1Loss()  # Huber loss

        # Μνήμη για την αποθήκευση εμπειριών
        self.memory = deque(maxlen=10000)

    def select_action(self, state):
        # Εξερεύνηση ή εκμετάλλευση
        if random.random() < self.epsilon:
            return random.randint(0, self.action_dim - 1)
        with torch.no_grad():
            state = state.to(self.device)
            return torch.argmax(self.policy_net(state)).item()

    def store_experience(self, state, action, reward, next_state, done):
        # Αποθήκευση εμπειρίας στη μνήμη
        self.memory.append((state, action, reward, next_state, done))

    def train(self, batch_size=32):
        # Αν η μνήμη δεν έχει αρκετές εμπειρίες, δεν κάνουμε εκπαίδευση
        if len(self.memory) < batch_size:
            return
        batch = random.sample(self.memory, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        # Προετοιμασία των δεδομένων
        states = torch.cat(states).to(self.device)
        actions = torch.LongTensor(actions).unsqueeze(1).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.cat(next_states).to(self.device)
        dones = torch.FloatTensor(dones).to(self.device)

        # Υπολογισμός των τιμών Q
        q_values = self.policy_net(states).gather(1, actions).squeeze(1)
        next_q_values = self.policy_net(next_states).max(1)[0]
        target_q_values = rewards + (1 - dones) * self.gamma * next_q_values  # Bellman Equation

        # Υπολογισμός της απώλειας
        loss = self.criterion(q_values, target_q_values.detach())
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

    def decay_epsilon(self):
        # Μείωση του epsilon για την εξισορρόπηση εξερεύνησης και εκμετάλλευσης
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def save(self, filename):
        # Αποθήκευση του policy network
        torch.save(self.policy_net.state_dict(), filename)

    def load(self, filename):
        # Φόρτωση του policy network
        self.policy_net.load_state_dict(torch.load(filename))



