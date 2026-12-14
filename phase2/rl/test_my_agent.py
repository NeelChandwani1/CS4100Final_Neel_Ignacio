from local_env import LocalEnv
from submission_agent import Agent

env = LocalEnv(seed=42)
agent = Agent()

scores = []
for ep in range(50):
    state = env.reset()
    done = False
    total = 0.0
    while not done:
        action = agent.act(state)
        next_state, reward, done = env.step(action)
        agent.update(state, action, reward, next_state, done)
        state = next_state
        total += reward
    scores.append(total)
    print(f"Episode {ep+1:3d}: {total:.2f}")

avg = sum(scores) / len(scores)
last10 = sum(scores[-10:]) / 10
print(f"\nAverage: {avg:.2f}  |  Last 10: {last10:.2f}")
