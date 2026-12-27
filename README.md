<div align="center">

# 🎯 reinforcement learning study

### 🌐 [robotics-study.github.io/reinforce_learning_basic](https://robotics-study.github.io/reinforce_learning_basic/)

알고리즘마다 유도와 증명을 읽고, 브라우저에서 모델을 직접 학습시켜 볼 수 있다. (한국어/English)

**numpy만으로 구현한 강화학습 알고리즘과, 같은 알고리즘을 브라우저에서 학습시키는 문서 사이트**

*Reinforcement learning algorithms written from scratch in Python and TypeScript, with a bilingual site
with models that train live in the browser.*

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)
![TypeScript](https://img.shields.io/badge/TypeScript-5-3178C6.svg)
![Dependencies](https://img.shields.io/badge/engine-numpy%20only-4DABCF.svg)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

| G1 휴머노이드를 밀어 보기 | 브라우저에서 걷기를 배운 Go2 | Q-learning이 찾은 경로 |
|:---:|:---:|:---:|
| ![G1 humanoid recovering from pushes](docs/media/g1_walk.gif) | ![Go2 walking](docs/media/go2_walk.gif) | ![Go2 following the learned path through a maze](docs/media/q_learning.gif) |

</div>

---

## ✨ 특징

- **🧠 브라우저에서 학습**: 녹화한 결과를 재생하지 않는다. 무작위 가중치에서 시작해 web worker에서 학습하고, 파라미터를 바꾸면 이전 학습 곡선과 비교할 수 있다.
- **🐕 3D 로봇**: Unitree Go2가 브라우저 안의 MuJoCo 물리 시뮬레이션에서 걷는 법을 배운다. 학습 도중의 어느 정책이든 다시 재생해 볼 수 있다. G1 휴머노이드는 미리 학습한 정책으로 걷고, 브라우저에서 실시간으로 조종하거나 밀어 볼 수 있다.
- **🔧 프레임워크 없는 구현**: 자동미분, 신경망, Adam, 학습 알고리즘을 모두 직접 구현했다. 학습 코드는 Python에서 numpy만 쓰고 TypeScript에서는 의존성이 없다. 3D 로봇의 물리만 MuJoCo가 계산한다.
- **🪞 두 언어의 결과 비교**: Python과 TypeScript가 난수를 같은 순서로 뽑는다. 스크립트가 두 구현의 학습 과정을 프레임마다 비교해 상대 오차 1e-6 안에서 같은지 확인한다.
- **📐 유도와 증명**: 수식마다 기호의 뜻을 바로 아래에 적고, 증명은 단계별로 펼쳐 볼 수 있다. 원 논문 링크를 단다.
- **🎛️ ablation 스위치**: replay buffer나 target network 같은 장치를 끄고 학습시켜 보면서 각각의 역할을 확인할 수 있다.

## 🗺️ 구현 현황

✅는 Python과 브라우저 엔진, 테스트, 문서 페이지가 모두 있고 두 엔진의 결과가 같다는 뜻이다. 🚧는 작성 중이다.

<!-- status:start -->
| 갈래 | 알고리즘 | 상태 | 원 논문 |
|---|---|:---:|---|
| foundations | [Multi-Armed Bandit](https://robotics-study.github.io/reinforce_learning_basic/algo/bandit) | ✅ | Auer, Cesa-Bianchi & Fischer (Machine Learning 2002) |
| foundations | [MDP와 Bellman equation](https://robotics-study.github.io/reinforce_learning_basic/algo/mdp) | ✅ | Bellman (J. Math. Mech. 1957) |
| foundations | [Dynamic Programming](https://robotics-study.github.io/reinforce_learning_basic/algo/dynamic_programming) | ✅ | Puterman & Shin (Management Science 1978) |
| tabular | [Monte Carlo Control](https://robotics-study.github.io/reinforce_learning_basic/algo/monte_carlo) | ✅ | Singh & Sutton (Machine Learning 1996) |
| tabular | [TD 학습과 TD(λ)](https://robotics-study.github.io/reinforce_learning_basic/algo/td_learning) | ✅ | Sutton (Machine Learning 1988) |
| tabular | [Sarsa와 Expected Sarsa](https://robotics-study.github.io/reinforce_learning_basic/algo/sarsa) | ✅ | Rummery & Niranjan (Cambridge TR 1994) · van Seijen et al. (ADPRL 2009) |
| tabular | [Q-Learning](https://robotics-study.github.io/reinforce_learning_basic/algo/q_learning) | ✅ | Watkins & Dayan (Machine Learning 1992) · van Hasselt (NeurIPS 2010) |
| tabular | [Dyna-Q](https://robotics-study.github.io/reinforce_learning_basic/algo/dyna_q) | ✅ | Sutton (ICML 1990) |
| value_based | [Function Approximation](https://robotics-study.github.io/reinforce_learning_basic/algo/function_approximation) | ✅ | Tsitsiklis & Van Roy (IEEE TAC 1997) · Baird (ICML 1995) |
| value_based | [Deep Q-Network](https://robotics-study.github.io/reinforce_learning_basic/algo/dqn) | ✅ | Mnih et al. (Nature 2015) |
| value_based | [Double, Dueling, Prioritized](https://robotics-study.github.io/reinforce_learning_basic/algo/dqn_extensions) | ✅ | van Hasselt et al. (AAAI 2016) · Wang et al. (ICML 2016) · Schaul et al. (ICLR 2016) |
| value_based | [Distributional RL](https://robotics-study.github.io/reinforce_learning_basic/algo/qr_dqn) | ✅ | Dabney et al. (AAAI 2018) |
| policy_gradient | [REINFORCE](https://robotics-study.github.io/reinforce_learning_basic/algo/reinforce) | ✅ | Williams (Machine Learning 1992) |
| policy_gradient | [Actor-Critic과 GAE](https://robotics-study.github.io/reinforce_learning_basic/algo/a2c) | ✅ | Mnih et al. (ICML 2016) · Schulman et al. (ICLR 2016) |
| policy_gradient | [TRPO](https://robotics-study.github.io/reinforce_learning_basic/algo/trpo) | ✅ | Schulman et al. (ICML 2015) |
| policy_gradient | [PPO](https://robotics-study.github.io/reinforce_learning_basic/algo/ppo) | ✅ | Schulman et al. (arXiv 2017) |
| continuous | [DDPG](https://robotics-study.github.io/reinforce_learning_basic/algo/ddpg) | ✅ | Lillicrap et al. (ICLR 2016) |
| continuous | [TD3](https://robotics-study.github.io/reinforce_learning_basic/algo/td3) | ✅ | Fujimoto et al. (ICML 2018) |
| continuous | [SAC](https://robotics-study.github.io/reinforce_learning_basic/algo/sac) | ✅ | Haarnoja et al. (ICML 2018) |
| model_based | [Learned Dynamics와 MPC](https://robotics-study.github.io/reinforce_learning_basic/algo/cem_mpc) | ✅ | Chua et al. (NeurIPS 2018) |
| model_based | [Monte Carlo Tree Search](https://robotics-study.github.io/reinforce_learning_basic/algo/mcts) | ✅ | Kocsis & Szepesvári (ECML 2006) |
| model_based | [AlphaZero](https://robotics-study.github.io/reinforce_learning_basic/algo/alphazero) | ✅ | Silver et al. (Science 2018) |
| model_based | [World Model과 Dreamer](https://robotics-study.github.io/reinforce_learning_basic/algo/world_model) | ✅ | Hafner et al. (Nature 2025) |
| offline | [Behavior Cloning과 DAgger](https://robotics-study.github.io/reinforce_learning_basic/algo/behavior_cloning) | ✅ | Pomerleau (NeurIPS 1988) · Ross et al. (AISTATS 2011) |
| offline | [Conservative Q-Learning](https://robotics-study.github.io/reinforce_learning_basic/algo/cql) | ✅ | Kumar et al. (NeurIPS 2020) |
| offline | [Implicit Q-Learning](https://robotics-study.github.io/reinforce_learning_basic/algo/iql) | ✅ | Kostrikov et al. (ICLR 2022) |
| offline | [Decision Transformer](https://robotics-study.github.io/reinforce_learning_basic/algo/decision_transformer) | ✅ | Chen et al. (NeurIPS 2021) |
| offline | [Diffusion Policy](https://robotics-study.github.io/reinforce_learning_basic/algo/diffusion_policy) | ✅ | Chi et al. (RSS 2023) |
| frontier | [Curiosity와 RND](https://robotics-study.github.io/reinforce_learning_basic/algo/rnd) | ✅ | Burda et al. (ICLR 2019) |
| frontier | [Domain Randomization](https://robotics-study.github.io/reinforce_learning_basic/algo/domain_randomization) | ✅ | Tobin et al. (IROS 2017) |
| frontier | [RLHF](https://robotics-study.github.io/reinforce_learning_basic/algo/rlhf) | ✅ | Christiano et al. (NeurIPS 2017) · Ouyang et al. (NeurIPS 2022) |
| frontier | [Direct Preference Optimization](https://robotics-study.github.io/reinforce_learning_basic/algo/dpo) | ✅ | Rafailov et al. (NeurIPS 2023) |
| frontier | [GRPO와 Reasoning](https://robotics-study.github.io/reinforce_learning_basic/algo/grpo) | ✅ | Shao et al. (arXiv 2024) |
| robotics | [ARS로 배우는 Go2 보행](https://robotics-study.github.io/reinforce_learning_basic/algo/go2_walk) | ✅ | Mania et al. (NeurIPS 2018) |
| robotics | [PPO로 배운 G1 휴머노이드 보행](https://robotics-study.github.io/reinforce_learning_basic/algo/g1_walk) | ✅ | Schulman et al. (arXiv 2017) · Rudin et al. (CoRL 2021) |
<!-- status:end -->

## 🚀 빠른 시작

```bash
# Python (>= 3.10)
python3 -m venv .venv && . .venv/bin/activate
pip install -e "python[dev]"

# 학습 실행: 이름, 파라미터, seed를 준다
python -m rl.run q_learning --set grid=maze --seed 1
python -m rl.run dqn --set use_target=false --every 20

# G1 휴머노이드 정책을 처음부터 다시 학습 (노트북에서 약 30분)
python -m rl.robotics.g1_train --steps 30000000
```

```bash
# 문서 사이트 (Node 22.12 이상)
cd document && yarn install && yarn dev
```

## 🧪 검증

```bash
cd python && pytest -n auto --cov=rl && ruff check . ../tools && mypy rl
cd ../document && yarn typecheck && yarn check:parity
```

`tools/export_golden.py`가 Python 실행 결과를 `document/scripts/golden/`에 저장하고, `yarn check:parity`가 브라우저 엔진으로 같은 실행을 되풀이해 비교한다.

## 📂 구조

```
configs/<section>/<slug>.json      파라미터 선언. Python과 브라우저가 같은 파일을 읽는다
python/rl/<section>/<slug>.py      알고리즘
python/rl/{core,nn,envs}           난수, replay buffer / 자동미분, 신경망 / 환경
document/src/libs/rl/              TypeScript 엔진
document/src/pages/<section>/      문서 페이지
```

알고리즘을 추가하는 순서와 문서 작성 규칙은 [CLAUDE.md](CLAUDE.md)에 있다.

## 🙏 외부 자료

Go2와 G1 모델은 Unitree Robotics가 공개한 것을 [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)에서 가져와 줄였다(BSD-3-Clause, [Go2](third_party/unitree_go2/LICENSE), [G1](third_party/unitree_g1/LICENSE)). 물리 계산은 [MuJoCo](https://github.com/google-deepmind/mujoco)(Apache-2.0), 3D 화면은 [three.js](https://github.com/mrdoob/three.js)(MIT)를 쓴다.

## 🔗 자매 저장소

[modern_robotics](https://github.com/robotics-study/modern_robotics) · [slam_basic](https://github.com/robotics-study/slam_basic) · [navigation_basic](https://github.com/robotics-study/navigation_basic) · [mrmp_introduction](https://github.com/robotics-study/mrmp_introduction)
