# Autonomous Driving with PPO in Highway-Env

**Student:** Alperen Doğan  
**Course:** CMP4501 – Applied Reinforcement Learning  
**Selected Track:** Option A – Autonomous Driving with Highway-Env  
**Algorithm:** Proximal Policy Optimization (PPO)

![Training evolution](assets/evolution.gif)

> The GIF above shows the agent at three stages: untrained, half-trained, and fully trained. If GitHub does not display it immediately, open `assets/evolution.gif` directly.

---

## 1. Project Overview

This project trains a reinforcement learning agent to drive an autonomous vehicle in dense highway traffic. The goal is to drive quickly while avoiding crashes, keeping stable lane behavior, and discouraging unnecessary lane changes.

The task is a multi-objective reinforcement learning problem because the agent must balance safety, speed, and lane discipline at the same time.

---

## 2. Methodology

### 2.1 Reward Function

The custom reward design used by the environment can be expressed as:

$$
R_t = w_s r_{speed} + w_l r_{lane} - w_c I_{collision} - w_{lc} I_{lane\_change}
$$

where:

- $r_{speed}$ rewards the agent for driving within the target speed range.
- $r_{lane}$ gives a small positive reward for stable right-lane discipline.
- $I_{collision}$ is 1 when a collision occurs and 0 otherwise.
- $I_{lane\_change}$ is 1 when the agent changes lane and 0 otherwise.
- $w_s$, $w_l$, $w_c$, and $w_{lc}$ control the relative importance of each objective.

In this implementation, the main environment weights are:

| Component | Value | Purpose |
|---|---:|---|
| Collision reward | -1.0 | Strongly penalizes unsafe behavior |
| High-speed reward | 0.4 | Encourages efficient driving |
| Right-lane reward | 0.1 | Promotes lane discipline |
| Lane-change reward | -0.05 | Discourages unstable weaving |
| Target speed range | 20–30 | Rewards useful highway speed |

This reward function is suitable because autonomous driving is not only about moving fast. A useful agent must learn that crashing is worse than being slow, and that unnecessary lane changes can create unstable behavior.

### 2.2 Model

The project uses **PPO**, a policy-gradient algorithm. PPO is appropriate because it is stable, widely used, and works well with continuous training updates. It limits overly large policy updates using clipping, which makes learning more reliable.

Key hyperparameters:

| Hyperparameter | Value |
|---|---:|
| Learning rate | 0.0003 |
| Discount factor $\gamma$ | 0.99 |
| GAE lambda | 0.95 |
| Rollout steps | 1024 |
| Batch size | 64 |
| Epochs per update | 10 |
| Clip range | 0.2 |
| Entropy coefficient | 0.01 |
| Network architecture | MLP: 256 → 256 |

The policy uses a multilayer perceptron because the selected observation type is kinematic, not raw pixels. This keeps the project CPU-friendly and makes training practical on a standard laptop.

### 2.3 States and Actions

The agent observes nearby vehicle information through kinematic features:

- vehicle presence,
- relative x-position,
- relative y-position,
- relative x-velocity,
- relative y-velocity.

The action space is discrete and contains high-level driving actions such as lane changes, speed control, and keeping the current driving behavior.

---

## 3. Training Analysis

### 3.1 Reward Graph

![Reward plot](assets/reward_plot.png)

The graph shows the mean evaluation reward at different checkpoints during training. The moving average is included to make the overall trend easier to interpret.

### 3.2 Commentary

At the beginning of training, the untrained policy behaves almost randomly. It often changes lanes without a clear reason and may crash early because it has not learned the cost of collision.

During the middle stage, the agent usually starts to survive longer and maintains speed more consistently. However, mistakes still occur, especially in dense traffic, because the policy is still exploring.

In the final stage, the agent is expected to show more stable behavior. PPO improves the policy gradually because the clipping mechanism prevents destructive updates. Some performance plateaus may occur when the agent learns a safe but conservative strategy. The entropy coefficient helps reduce this problem by encouraging exploration.

---

## 4. Challenges and Failures

One major challenge was reward balancing. If the speed reward is too high, the car may learn to drive aggressively and crash. If the collision penalty dominates too strongly, the car may become overly conservative and fail to use the road efficiently.

To address this, the reward weights were adjusted so that collision avoidance remains the most important objective, while speed and lane discipline still contribute to the final behavior. A small penalty for lane changes was also added to reduce unnecessary weaving.

---

## 5. Repository Structure

```text
highway_ppo_project/
├── README.md
├── requirements.txt
├── src/
│   ├── config.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   ├── record_video.py
│   ├── smoke_test.py
│   └── utils.py
├── assets/
│   ├── evolution.gif
│   └── reward_plot.png
├── models/
└── videos/
```

---

## 6. How to Run

Create a virtual environment:

```bash
python -m venv .venv
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run a quick installation test:

```bash
python src/smoke_test.py
```

Train the agent:

```bash
python src/train.py
```

Evaluate the final model:

```bash
python src/evaluate.py --model models/ppo_fully_trained.zip
```

Generate videos:

```bash
python src/record_video.py
```

After generating the final GIF, copy it into the assets folder:

```bash
copy videos\evolution.gif assets\evolution.gif
```

---

## 7. Reproducibility Notes

- Random seed: 42
- Environment: `highway-fast-v0`
- Library: Stable-Baselines3 PPO
- Observation type: kinematic observation
- Action type: discrete meta action

---

## 8. Conclusion

This project demonstrates how reinforcement learning can be used for autonomous driving decision-making. The trained PPO agent learns to balance speed, safety, and lane discipline in a dynamic traffic environment. The final result is presented through source code, training graphs, and an evolution GIF showing policy improvement over time.
