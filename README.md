# Deep Reinforcement Learning for Autonomous Vehicle Control
## End-to-End Continuous Control using PPO in Gymnasium CarRacing-v3 with Physical Telemetry Constraints

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1.0-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Gymnasium](https://img.shields.io/badge/Gymnasium-1.2.3-00DF89?logo=gymnasium&logoColor=white)](https://gymnasium.farama.org/)
[![Hydra](https://img.shields.io/badge/Config-Hydra-black?logo=hydra)](https://hydra.cc/)
[![Academic Project](https://img.shields.io/badge/Academic-Cranfield_University-002D62)](#12-author--academic-context)

---

## 2. Abstract / Executive Summary

This project implements a robust **Proximal Policy Optimization (PPO)** framework in PyTorch to solve the continuous autonomous driving task within the **Gymnasium `CarRacing-v3`** simulation engine. Formulated as a **Partially Observable Markov Decision Process (POMDP)**, the agent maps high-dimensional visual streams directly to continuous, bounded steering, throttle, and brake actuations without relying on classical modular state estimation (e.g., SLAM). 

The core contribution of this work lies in addressing the common reinforcement learning pitfall of *score optimization vs. physical viability*. While standard policies maximize return by exploiting physics engine inaccuracies through high-frequency, oscillating steering ("bang-bang" control), this work introduces a **custom physical telemetry evaluation framework**. By monitoring and penalizing **Steering Jerk (instability)** and **speed distribution**, we systematically trace and analyze the emergence of smooth, predictive driving policies. Built with standard engineering practices, the codebase leverages **Hydra** for absolute configuration reproducibility, **TensorBoard** for multi-run metrics tracking, and recursive **checkpoint stitching** for robust recovery of interrupted training schedules.

---

## 3. Problem Definition

Autonomous driving in `CarRacing-v3` represents a highly challenging benchmark at the intersection of deep computer vision and continuous optimal control. The vehicle is governed by the Box2D engine, simulating complex, non-linear rigid body physics such as lateral friction, inertia, tire slip, and drift. 

```text
+------------------+     Visual State st      +-----------------+
|                  | -----------------------> |                 |
|   Gymnasium      |                          |   PPO Agent     |
|   Box2D Env      |                          |  (Actor-Critic) |
|                  | <----------------------- |                 |
+------------------+    Continuous Action     +-----------------+
                         at = [Steering,
                               Gas, Brake]
```

### The Technical Challenges:

1. **High-Dimensional Pixels-to-Actuation Mapping**:
   The input state space consists of $96 \times 96 \times 3$ RGB top-down pixels. The agent is forced to extract visual features (lane boundaries, curves, track borders) implicitly, with no pre-existing geometry or path planning layers.

2. **Continuous, Bound-Constrained Control ($\mathcal{A} \subset \mathbb{R}^3$)**:
   The action vector at step $t$ is continuous:
   $$\mathbf{a}_t = [\delta_t, \alpha_t, \beta_t]^\top$$
   *   $\delta_t \in [-1, 1]$: Steering angle (extreme left to extreme right)
   *   $\alpha_t \in [0, 1]$: Throttle/Gas
   *   $\beta_t \in [0, 1]$: Braking
   
   Unlike discrete spaces, this precludes value-based methods (e.g., Deep Q-Networks) that rely on the $\max_a Q(s,a)$ operator. Additionally, the Gaussian policy has support over $(-\infty, \infty)$, forcing standard continuous action clipping which introduces gradient estimation biases at action boundaries.

3. **Inherent Partial Observability (POMDP violation)**:
   A single, static image frame $I_t$ contains road geometries but lacks instantaneous velocity ($\dot{x}_t, \dot{y}_t$), acceleration ($\ddot{x}_t, \ddot{y}_t$), and yaw rate vectors. Relying on single frames forces the policy to react statically, leading to severe oscillatory tracking behavior and a complete inability to anticipate vehicle inertia in corners.

4. **Dissonance in Objective Optimization**:
   The standard environment reward is structured to maximize progress along a randomized Bézier-curve track:
   $$R_t = -\frac{0.1}{\text{frame}} + \frac{1000}{N_{\text{tiles}}}$$
   While mathematically sound, policies trained on this raw scalar signal exclusively optimize for track progression. In doing so, they exploit the physics simulator to achieve maximum scores by engaging in aggressive "bang-bang" control. This exhibits massive, high-frequency steering Jerk, which would cause immediate mechanical failure or catastrophic trajectory tracking on physical hardware.


## 4. Methodology

### 4.1 Reinforcement Learning Setup

The navigation task is formulated as a Partially Observable Markov Decision Process (POMDP). The agent maps raw visual inputs to continuous control commands.

#### State Space Engineering ($\mathcal{S}$)
To resolve partial observability (lack of instantaneous velocity/acceleration vectors in a single frame), input observations are processed in `src/env_wrapper.py`:
1. **Grayscale**: Converted from $96 \times 96 \times 3$ to $96 \times 96 \times 1$ to remove redundant color noise.
2. **Normalization**: Scaled to $[0.0, 1.0]$ to stabilize gradient updates.
3. **Temporal Frame Stacking**: The current frame is stacked with $k-1$ historical frames. The baseline uses $k=4$, yielding:
   $$\mathbf{s}_t \in \mathbb{R}^{4 \times 96 \times 96}$$

ASCII State Pipeline:
```text
Raw Frame (96x96x3) -> Grayscale (96x96x1) -> Normalize (0-1) -> Stack (4x96x96)
```

#### Action Space Parameterization ($\mathcal{A}$)
The agent outputs a continuous action vector $\mathbf{a}_t = [\delta_t, \alpha_t, \beta_t]^\top$:
*   $\delta_t \in [-1.0, 1.0]$: Steering angle
*   $\alpha_t \in [0.0, 1.0]$: Gas/Throttle
*   $\beta_t \in [0.0, 1.0]$: Braking

ultivariate diagonal Gaussian distribution $\mathcal{N}(\boldsymbol{\mu}(\mathbf{s}t), \boldsymbol{\Sigma})$. Sampled actions are clipped to legal environment bounds prior to execution: $$\mathbf{a}{\text{env}} = \text{clip}(\mathbf{a}_{\text{sampled}}, \text{low}, \text{high})$$

#### Reward Shaping Strategy
To prevent unstable steering behaviors and avoid local optima, the default reward is shaped using custom modular wrappers:
$$r_t^{\text{total}} = r_t^{\text{env}} + \lambda_{\text{smooth}} \cdot P_{\text{smooth}} + \lambda_{\text{speed}} \cdot P_{\text{speed}} + P_{\text{survival}}$$

*   **Environmental Reward ($r_t^{\text{env}}$)**: Base score ($-0.1$ per frame, $+1000/N$ per tile).
*   **Steering Jerk Penalty ($P_{\text{smooth}}$)**: Penalizes sudden high-frequency steering adjustments: $P_{\text{smooth}} = -|\delta_t - \delta_{t-1}|$.
*   **Speed Limit Hinge Loss ($P_{\text{speed}}$)**: Robust linear penalty for speeding: $P_{\text{speed}} = -\max(0, v_t - v_{\text{limit}})$.
*   **Early Stop Wrapper**: Gracefully terminates the episode with a $-50.0$ penalty if the agent's performance drops below a strict threshold (e.g., spinning out in the grass).

---

### 4.2 PPO Algorithm

The policy is optimized using Proximal Policy Optimization (PPO) with the following features:

*   **Clipped Objective**: Bounded updates ($\epsilon = 0.2$) prevent destructive policy shifts:
    $$L^{\text{CLIP}}(\theta) = \hat{\mathbb{E}}_t \left[ \min\left(r_t(\theta)\hat{A}_t, \, \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_t\right) \right]$$
*   **Advantage Estimation**: Generalized Advantage Estimation (GAE with $\gamma = 0.99, \lambda = 0.95$) balances bias and variance. Advantages are normalized at the batch level.
*   **Partial Episode Bootstrapping**: Corrects time-limit truncation bias. When an episode is truncated by the simulator, the terminal reward is bootstrapped using the critic's value estimate:
    $$r_T \leftarrow r_T + \gamma V_\phi(\mathbf{s}_{T})$$

---

### 4.3 Model Architecture

Implemented in `src/network.py`, the network uses a shared convolutional backbone to jointly train feature representations for both policy execution (Actor) and state evaluation (Critic).

#### Shared Convolutional Encoder
1.  **Conv2D**: 32 filters, $8\times8$, stride 4, padding 0 -> ReLU
2.  **Conv2D**: 64 filters, $4\times4$, stride 2, padding 0 -> ReLU
3.  **Conv2D**: 64 filters, $3\times3$, stride 1, padding 0 -> ReLU
4.  **Flatten**: Projects output volume ($64 \times 8 \times 8$) to a 4096-dimensional vector.

#### Separate MLP Heads
*   **Actor Branch**: FC 512 -> ReLU -> Linear output of $\boldsymbol{\mu}(\mathbf{s}_t) \in \mathbb{R}^3$. Standard deviation is parameterized as a learned, state-independent parameter vector initialized to $\boldsymbol{\sigma} = \mathbf{1}$.
*   **Critic Branch**: FC 512 -> ReLU -> Linear output of value $V_\phi(\mathbf{s}_t) \in \mathbb{R}^1$.

#### Weight Initialization
Orthogonal initialization is applied globally:
*   Hidden/Conv layers: gain of $\sqrt{2}$ (optimal for ReLU).
*   Actor head: gain of $0.01$ (forces initial actions near zero).
*   Critic head: gain of $1.0$.

---

### 4.4 Training Pipeline

The training workflow handles data collection and policy updates iteratively:

1.  **Data Collection**: Synchronous parallel execution across $N_{\text{envs}} = 4$ environments. Collects trajectory rollouts of $N_{\text{steps}} = 1024$ steps.
2.  **Reward Scaling**: Trajectory rewards are scaled by $\alpha = 0.01$ to balance the gradient magnitude between the actor and critic losses, preventing representation collapse.
3.  **Minibatch Gradient Descent**: Flat rollout buffers are shuffled, split, and optimized over $K_{\text{epochs}} = 10$ epochs via Adam.

## 5. Implementation Details

The codebase is engineered with modular, object-oriented principles to decouple environment wrappers, reinforcement learning algorithms, and configuration schemas.

### 5.1 Technology Stack & Core Libraries
*   **Deep Learning**: PyTorch (`torch==2.1.0`) for GPU-accelerated tensor operations and gradient auto-differentiation [24].
*   **Environment**: Gymnasium (`gymnasium==1.2.3`) integrated with the Box2D physics engine [8].
*   **Experiment Management**: Hydra (`hydra-core`) for YAML-based configuration inheritance and structured logs [12].
*   **Analysis & Visualization**: TensorBoard, Pandas, and Seaborn for parsing and plotting telemetry trends [9, 157].

### 5.2 Engineering Best Practices
1.  **Strict Reproducibility**: High-fidelity seeding across Python, NumPy, PyTorch CPU/GPU, and CUDA cuDNN backends (fully disabling non-deterministic algorithms) [48-66].
2.  **Configuration Lineage**: Hydra config structures (`conf/`) ensure no hyperparameters are hardcoded, enabling strict tracking of training metadata [1-31].
3.  **Physical Telemetry Logging**: A customized `TelemetryWrapper` directly accesses the underlying Box2D C++ solver instance (`env.unwrapped.car`) [84-90] to compute real-time physics variables (linear velocity vectors, steering angle adjustments, and jerk magnitudes) [91-104].
4.  **Fault Tolerance**: Implemented dynamic signal catching during training; a manual keyboard interrupt (`Ctrl+C`) intercepts execution to safely pickle the network weights and optimizer states into `model_interrupted.pth` [114-118].

---

## 6. Experiments

### 6.1 Hyperparameter Specifications
The training schedules are executed under two primary configurations driven by the Hydra YAML parameters:

| Hyperparameter | Baseline Configuration | Long Run Configuration |
| :--- | :--- | :--- |
| **Environment ID** | `CarRacing-v3` [2] | `CarRacing-v3` |
| **Total Timesteps** | $3 \times 10^5$ [15] | $2 \times 10^6$ [20] |
| **Parallel Envs ($N_{\text{envs}}$)** | 4 [6] | 4 |
| **Steps per Rollout ($N_{\text{steps}}$)** | 1024 [15] | 2048 [7] |
| **Batch Size / Minibatch** | 64 [15] | 128 [10] |
| **PPO Epochs ($K$)** | 10 [11] | 10 [11] |
| **Hidden Units ($H$)** | 256 [15] | 512 [3] |
| **Learning Rate ($\alpha$)** | $3 \times 10^{-4}$ (Constant) [15] | $3 \times 10^{-4}$ (Annealed) [25] |
| **GAE Parameters** | $\gamma = 0.99, \, \lambda = 0.95$ [16-17] | $\gamma = 0.99, \, \lambda = 0.95$ |
| **Entropy Coef ($\beta$)** | 0.01 [15] | 0.00 (Annealed) [19, 26] |
| **Clip Range ($\epsilon$)** | 0.2 [18] | 0.2 |

### 6.2 Evaluation & Generalization Protocol
To test policy stability and zero-shot generalization capabilities, trained models are evaluated on 20 topologically unique, procedurally generated tracks.
*   **Seed Offsetting**: Evaluation uses a strict offset (Seed + $10^6$) to guarantee that testing environments have never been encountered during policy updates [107-111].
*   **Evaluation Metrics**:
    *   **Task Performance**: Episodic Return (Total score) and Completion Rate.
    *   **Physical Telemetry**: Speed profile (m/s) and Steering Jerk (control smoothness).

### 6.3 Ablation Studies Overview
Four parameter sweeps were executed to isolate the contributions of specific algorithmic choices:
1.  **Study 1: Temporal Context**: Tested frame-stacking lengths $k \in \{1, 2, 4, 6\}$ [23] to evaluate how the representation of time affects control.
2.  **Study 2: Network Capacity**: Evaluated model sizes $H \in \{128, 256, 512\}$ [23] to identify the representational bottleneck.
3.  **Study 3: Exploration Dynamics**: Checked sensitivity to the entropy coefficient $\beta \in \{0.0, 0.01, 0.1\}$ [23].
4.  **Study 4: Reward Shaping Constraints**: Scaled steering jerk penalties $\lambda_{\text{smooth}} \in \{0.0, 0.001, 0.1, 0.5\}$ [23] to investigate the boundaries of reward hacking.



## 7. Results

### 7.1 Learning Dynamics: Baseline vs. Long Run

The PPO agent was trained and evaluated under two main timelines to analyze both early stagnation trends and the emergence of high-speed optimal control.

#### 1. Baseline Run ($H=256$, $3 \times 10^5$ steps)
In early training, the agent quickly prioritizes survival over progression, rapidly maximizing episode length but plateauing at a low episodic return of **$\approx 90$ points**. 

*   **Behavioral Profile**: A highly conservative, "safety-first" policy. The agent maintains a low speed ($\approx 11$ m/s) and survives the 1000-step horizon by coasting and taking suboptimal, off-track lines.
*   **Control Pattern**: Characterized by massive, high-frequency steering corrections ("bang-bang" control) to stay on-track, resulting in a high Jerk metric ($\approx 0.97$).

#### 2. Long Run ($H=512$, $2 \times 10^6$ steps)
Scaling network capacity and training horizon triggers a major policy breakthrough. Between **400k and 600k steps**, the agent undergoes a rapid performance surge, with episodic returns peaking at **$\approx 560$ points**.

*   **Behavioral Profile**: The agent learns to actively accelerate on straights ($>30$ m/s) and actively apply braking forces in sharp curves. 
*   **Control Pattern**: Stable, predictive, and low-jerk cornering trajectories emerge strictly as a late-stage capability (acquired post 1.5M steps).

#### Training Curves Comparison
![Episodic Return Baseline vs Long Run](outputs/analysis/inspections/Baseline_Earlystop_Threshold_20_50_80/return.png)
*Figure 7.1: Comparative training curves showing the breakthrough performance surge of the expanded-capacity Long Run over the early-stagnating Baseline.*

![Average Speed over Training](outputs/analysis/inspections/Baseline_Earlystop_Threshold_20_50_80/telemetry_speed.png)
*Figure 7.2: Speed profile evolution showing the Baseline model trapped in a low-speed coasting regime, while the Long Run successfully learns high-speed acceleration.*

---

### 7.2 Quantitative Ablation Analysis

#### Ablation Study 1: Temporal Context (Frame Stacking)
Evaluating temporal context sizes $k \in \{1, 2, 4, 6\}$ under a constant $300\text{k}$ training budget:

| Frame Stack ($k$) | Peak Return | Max Speed (m/s) | Jerk (Stability) | Control Profile |
| :---: | :---: | :---: | :---: | :--- |
| **1** | $\approx 295$ | $\approx 23$ | $> 1.30$ | Highly Unstable (Bang-Bang) |
| **2** | $\approx 260$ | $\approx 14$ | $\approx 1.25$ | Unstable |
| **4 (Baseline)** | $\approx 90$ | $\approx 11$ | $\approx 0.97$ | Smooth |
| **6** | $\approx 85$ | $\approx 12$ | $\approx 1.05$ | Moderate Jitter |

*   **Single Frame Leakage**: The $k=1$ agent achieves high early returns because of information leakage from the game's dashboard speed indicator. However, lacking temporal velocity history, it remains a purely reactive, violently oscillating controller.
*   **Baseline Selection**: $k=4$ represents the optimal structural trade-off, mitigating control instability and fostering smooth, physically stable trajectories.

#### Ablation Study 2: Network Capacity (Hidden Size)
Evaluating hidden layers dimension $H \in \{128, 256, 512\}$ over a $300\text{k}$ budget:

| Hidden Size ($H$) | Peak Return | Max Speed (m/s) | Final Entropy | Value Loss Profile |
| :---: | :---: | :---: | :---: | :--- |
| **128** | $\approx 140$ | $\approx 10-12$ | $3.65$ | Flat |
| **256 (Baseline)**| $\approx 90$ | $\approx 10-12$ | $2.35$ | Flat |
| **512** | $\approx 360$ | $> 30$ | $2.35$ | High-Variance (Discovery Events) |

*   **Representational Bottleneck**: Models with $H \le 256$ units lack the expressiveness required to map complex visual features to non-linear physical dynamics, stagnating in flat value-loss local minima.
*   **Discovery Spikes**: The $H=512$ model successfully converges to high-speed driving. Spikes in value loss correlate with "discovery events" where the actor breaks into novel, high-speed regimes, forcing the critic to readapt.

#### Ablation Study 3: Exploration Dynamics (Entropy Coefficient)
Evaluating exploration noise scaling $\beta \in \{0.0, 0.01, 0.1\}$:

| Entropy Coef ($\beta$) | Peak Return | Final Entropy | Jerk (Stability) | Policy Outcome |
| :---: | :---: | :---: | :---: | :--- |
| **0.0** | $\approx 80$ | Rapid Collapse ($<1.5$) | $\approx 0.60$ | Premature Stagnation |
| **0.01 (Baseline)**| $\approx 180$ | Gradual Anneal ($2.35$) | $\approx 0.97$ | Optimal Exploration |
| **0.1** | $\approx -50$ | Sustained High ($>4.2$) | $> 1.50$ | Noisy Failure (Persistent Jitter) |

*   **Deterministic Collapse**: Disabling exploration ($\beta=0.0$) collapses the policy before it can discover active braking or acceleration. 
*   **Noise Overpowering**: Setting $\beta=0.1$ injects excessive action randomness, causing permanent, erratic control jitter that degrades the learning signal.

#### Ablation Study 4: Modular Reward Shaping (Steering Penalty)
Evaluating the steering jerk penalty weight $\lambda_{\text{smooth}} \in \{0.0, 0.001, 0.1, 0.5\}$:

| Steering Penalty ($\lambda$) | Peak Return | Final Jerk | Max Speed (m/s) | Policy Outcome |
| :---: | :---: | :---: | :---: | :--- |
| **0.0 (Baseline)** | $\approx 90$ | $\approx 0.97$ | $\approx 11$ | Bang-Bang Progression |
| **0.001** | $\approx -25$ | $\approx 0.65$ | $\approx 8$ | Degraded Progression |
| **0.1** | $-100$ (Floor) | $< 0.10$ | $< 2.5$ | Reward Hacking (Immobility) |
| **0.5** | $-100$ (Floor) | $< 0.10$ | $< 2.5$ | Reward Hacking (Immobility) |

*   **Reward Hacking Anomaly**: Introducing heavy steering penalties ($\lambda \ge 0.1$) causes a complete policy collapse. To minimize the steering penalty, the agent exploits the environment by remaining entirely motionless at the starting line or steering directly off-track to force an early termination, minimizing dense time-elapsed penalties.

---

### 7.3 Generalization & Telemetry Performance on Unseen Tracks

Evaluating the Baseline policy on 20 out-of-distribution, procedurally generated tracks (using evaluation seed offset $+10^6$) highlights the generalization gap:

| Configuration | Mean Return | Avg Speed (m/s) | Avg Jerk (Instability) | Completion Rate |
| :--- | :---: | :---: | :---: | :---: |
| **Baseline (Short Run)** | $-0.17 \pm 0.13$ | $7.49$ | $0.53$ | $< 1\%$ |

*   **Generalization Gap**: Despite surviving the 1000-step time horizon, the baseline policy collapses during out-of-distribution evaluation. This confirms the policy's fragility and reveals that its training success relied on stochastic dithering rather than learning robust, generalized driving laws.

---

## 8. Discussion

### 8.1 The Reward Hypothesis vs. Driving Quality
A key observation of this project is the misalignment between reward maximization and physical safety constraints. In standard reinforcement learning, the scalar return remains the sole optimization objective. In `CarRacing-v3`, maximizing the progress reward naturally favors high-frequency, oscillating steering commands ("bang-bang" control) because the simulator's simplified lateral physics lack structural costs for mechanical wear. This simulation-to-reality gap presents a major deployment risk, as policies optimized for simulator inaccuracies fail catastrophically on physical hardware.

### 8.2 The "Phantom Braking" Anomaly (Structural Bias)
Early iterations of our continuous-control pipeline suffered from severe policy collapse during deterministic evaluation. Our analysis traced this back to the mathematical initialization of the policy heads:
1.  **Sigmoid/Tanh Output Bias**: Standard continuous RL architectures often bound action spaces (e.g., Gas, Brake) using Sigmoid functions.
2.  **Structural Initialization Drift**: At initialization, linear output layers output weights near zero. Passing $0$ through a Sigmoid outputs a mean action of $0.5$:
    $$\text{Sigmoid}(0) = 0.5$$
3.  **Conflict**: The vehicle receives concurrent command signals for $50\%$ throttle and $50\%$ braking. During stochastic training, high exploration variance ($\boldsymbol{\sigma} \approx 1.0$) masks this conflict by sampling extreme, viable inputs (e.g., full throttle, no brake). However, during deterministic evaluation, exploration is disabled. The model executes the pure mean actions ($\boldsymbol{\mu} = [0.0, 0.5, 0.5]$), stalling the vehicle at the starting line and causing total policy failure.
4.  **The Solution**: This project resolved this bottleneck by outputting **unbounded raw logits** from the policy head and applying hard, physics-safe clipping *outside* the policy distribution graph, preserving unbiased early exploration.

### 8.3 Limitations of Model-Free End-to-End Control
1.  **Opacity & Diagnosability**: Because the policy is a monolithic, deep visual-to-actuation network, isolating failure points is mathematically impossible. A collision cannot be cleanly attributed to a perception error (e.g., misidentifying road edges) or a control error (e.g., incorrect steering gain).
2.  **Causal Confusion**: The surprising success of the single-frame agent ($k=1$) in training suggests the network exploits superficial correlation markers (like dashboard speedometers) rather than learning true physical dynamics (friction, slip, mass). This lacks causal robustness, leaving the model highly vulnerable to domain shifts.
3.  **Unimodal Policy Failure**: By parameterizing the policy as a unimodal Gaussian $\mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\sigma})$, PPO is structurally incapable of handling multimodal decision boundaries (such as deciding whether to pass an obstacle on the left OR right). Attempting to resolve both modes causes the model to output their mathematical average, leading to a collision.
