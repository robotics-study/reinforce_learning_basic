# reinforce_learning_basic

강화학습 학습 노트. 로보틱스 사이트이므로 예시는 되도록 로봇을 3D로 보여 준다. 알고리즘을 numpy만으로 Python에 구현하고, 같은 알고리즘을 TypeScript로 옮겨 문서 사이트에서 **브라우저가 직접 학습**하게 한다. 저장된 결과를 재생하지 않는다. 예외는 브라우저에서 배우기에 너무 오래 걸리는 G1뿐이다. 저장소 코드로 미리 학습한 정책을 쓰고, 화면에 그렇게 밝히며, 물리는 실시간으로 계산한다.

자매 저장소: [navigation_basic](https://github.com/robotics-study/navigation_basic), [slam_basic](https://github.com/robotics-study/slam_basic), [mrmp_introduction](https://github.com/robotics-study/mrmp_introduction), [modern_robotics](https://github.com/robotics-study/modern_robotics).

## 저장소 구조

```
configs/<section>/<slug>.json     파라미터 선언과 golden 설정. Python과 브라우저가 같은 파일을 읽는다
configs/envs/gridworlds.json      격자 지도
configs/envs/<robot>.xml          로봇의 물리 모델(MuJoCo). mesh는 document/public/robots/<robot>.bin
tools/pack_robot.py               MuJoCo Menagerie의 로봇을 위 두 파일로 줄인다. 라이선스는 third_party/에 둔다
python/rl/core, nn, envs          난수, 파라미터, Frame, replay, 정책 / 자동미분, MLP, Adam / 환경
python/rl/<section>/<slug>.py     알고리즘. run(ctx) 제너레이터 하나
python/tests/test_<section>_<slug>.py
tools/record_stride.py            경로를 따라 걷는 장면에 쓰는 Go2의 한 걸음을 기록한다
policies/g1_walk.json             미리 학습한 G1 정책. `python -m rl.robotics.g1_train`이 쓴다
tools/export_golden.py            Python 실행 결과를 document/scripts/golden/<slug>.json으로 저장
document/src/libs/rl/             위 python/rl의 TypeScript 미러 (algorithms/<section>/<slug>.ts)
document/src/components/lab/      TrainingLab(실험대), LineChart, scenes(장면)
document/src/pages/registry.ts    사이트 목차. 페이지 정보는 pages/<section>/index.ts에 있다
document/src/pages/<section>/     intro.tsx(대분류 소개)와 <slug>.tsx(알고리즘 페이지)
```

대분류는 `foundations`, `tabular`, `value_based`, `policy_gradient`, `continuous`, `model_based`, `offline`, `frontier`, `robotics`다. 디렉토리 이름은 어디서나 같다.

## 엔진 규칙

- 알고리즘은 `run(ctx)` 하나를 내보내고 볼 만한 시점(episode, sweep, 갱신)마다 `Frame{t, metrics, arrays}`를 낸다. `metrics`는 곡선이 되는 스칼라, `arrays`는 장면이 그리는 1차원 숫자 배열이다. 화면이 필요로 하는 정보는 모두 Frame으로 내보내고, 화면이 알고리즘 내부를 들여다보지 않는다.
- 난수는 `core/rng`만 쓴다. **두 언어가 난수를 뽑는 순서까지 같아야** 결과가 일치한다. `np.random`, `Math.random`은 금지다. TypeScript 짝이 없는 `g1_train`만 예외다.
- 파라미터는 config에 선언하고 매직 넘버를 코드에 심지 않는다. 배우는 사람이 바꿔 보면 차이가 보이는 것(ablation 스위치 포함)을 파라미터로 만든다.
- 외부 학습 프레임워크를 쓰지 않는다. Python은 numpy, TypeScript는 의존성 없음. 물리 엔진만 예외로 MuJoCo를 쓰고, 두 언어의 MuJoCo 버전을 똑같이 맞춘다. 비동기로 받아야 하는 것은 알고리즘 모듈이 `prepare()`로 내보낸다.
- 3D 로봇은 `RobotView`에 body들의 자세(`poses`)를 Frame으로 넘겨 그린다. 격자, 카트, 진자, 이동 로봇은 `scenes`의 3D 장면(`RobotGridScene`, `CartPoleScene`, `PendulumScene`, `PointNavScene`)을 쓴다. 새 3D 장면은 `useStage` 위에 만든다. three.js는 lazy import로만 부른다.
- 의존 방향: `core` ← `envs`, `nn` ← 알고리즘. 대분류끼리 서로 import하지 않는다. 둘 이상이 쓰는 코드는 `core`, `nn`, `envs`로 올리고, 한 대분류 안에서만 쓰면 그 대분류의 `common`에 둔다.
- 시간 제한으로 끊긴 것(`truncated`)과 진짜 종료(`terminated`)를 구분한다. bootstrap을 없애는 것은 진짜 종료뿐이다.
- 브라우저에서 기본 설정으로 1분 안에 배운 티가 나야 한다. 상태가 작은 환경과 작은 신경망을 쓴다.
- `python/rl/**`와 `document/src/libs/rl/algorithms/**`는 사이트에 소스로 그대로 노출된다. **주석을 영어로** 쓴다. 나머지 `document/src`의 주석은 한국어다. 주석은 WHY만 적는다.

### 새 알고리즘 추가 순서

1. `configs/<section>/<slug>.json` 작성. `golden`에는 몇 초 안에 끝나는 작은 설정을 둔다.
2. `python/rl/<section>/<slug>.py` 구현.
3. 테스트 작성. (a) 정답을 아는 작은 문제나 손으로 계산한 값과 비교, (b) 학습 뒤 성능이 처음보다 분명히 좋아지는지, (c) ablation 스위치가 도는지. 파일별 라인 커버리지 90% 이상.
4. `document/src/libs/rl/algorithms/<section>/<slug>.ts`로 옮기고 `python tools/export_golden.py <slug>` 뒤 `node document/scripts/check-parity.mjs <slug>`가 통과하는지 확인.
5. 페이지를 쓰고 `pages/<section>/index.ts`에 `blurb`, `contents`, `sections`를 채운다.
6. README 표 갱신.

## 페이지 규칙

견본은 `pages/tabular/q_learning.tsx`(tabular)와 `pages/value_based/dqn.tsx`(심층 학습)다.

- 순서: 도입 문단 → 개념과 유도(h2 한두 개) → Properties and Complexity → The Algorithm → 증명(`Proof`) → Demo → Implementation → References. `index.ts`의 `sections`는 렌더된 h2와 **글자까지 같아야** 한다.
- 대분류 소개(`intro.tsx`)는 그 갈래가 푸는 문제, 페이지들의 관계, 읽는 데 필요한 배경을 다룬다.
- **수식**: 모든 `BlockMath` 바로 아래에 `Terms`로 그 수식의 **모든** 기호를 설명한다. 다른 페이지에서 정의한 기호도 다시 적는다. 그 알고리즘이 새로 도입한 항은 "새로 추가된 항"으로 표시한다. 본문 폭(약 720px)을 넘는 식은 `gathered`로 나눈다.
- **The Algorithm**: 요약 문단 → `Pseudocode`(`# 1`, `# 2` 표시) → 같은 번호의 목록으로 무엇을 왜 하는지 설명. 흔한 실수를 적는다.
- **증명**: 가정 → 부등식 전개 → 결론의 단계형. 성립하지 않는 보장을 성립한다고 쓰지 않는다.
- **Demo**: `TrainingLab`을 쓴다. 본문이 "이렇게 해 보면 이렇게 된다"고 쓴 것은 실제로 seed 여러 개로 돌려 확인한 것이어야 한다. 하이퍼파라미터의 뜻은 이론 문단에서 설명하고 Parameters 절은 만들지 않는다.
- **Implementation**: `?raw`로 저장소 파일을 그대로 `Source`에 넘긴다. 사본 금지.
- **References**: 원 논문의 DOI나 arXiv 링크. 제목, 저자, 연도가 링크와 맞는지 확인한다.

### 글쓰기 규칙

- `<T en ko>`와 `t(en, ko)`로 두 언어를 쓴다. 한국어는 번역이 아니라 같은 내용을 한국어로 새로 쓴다. 영어 페이지에 한국어가 보이면 안 된다.
- **AI가 쓴 티가 나는 상투적인 표현 금지.** 제목과 본문, 홈 카드, 메타 설명 모두 해당한다.
  - "From X to Y", "X에서 Y로", "~부터 ~까지", "~를 한눈에", "~의 여정", "살펴보자", "파헤친다"
  - 짝을 맞춘 구호("문제 둘, 장치 둘"), "단순한 X가 아니라 Y다", "핵심은 ~이다", "마법", "강력한", "delve", "unlock", "seamless", "powerful", "It's not X, it's Y"
  - 문단 끝마다 붙는 요약 한 줄, 습관적인 세 개 나열
  - 제목은 다루는 대상을 그대로 적는다: "Approximating Q with a Neural Network" / "신경망으로 Q 근사하기"
- 한국어 문장에 em-dash 삽입구와 세미콜론 연결을 쓰지 않는다. 문장을 나눈다.
- 조사는 앞의 영어나 수식에 붙인다: "DQN은", "`<InlineMath/>`를".
- **용어는 원 논문을 따른다.** 개념, 방법, 지표, 단계의 이름은 인용한 논문이나 교과서의 용어를 쓰고 새로 만들지 않는다. 정해진 용어가 없으면 이름을 붙이지 않고 문장으로 설명한다. 이 사이트가 직접 재는 값의 이름과 그에 맞는 코드 식별자(metric key, 함수, scene 이름)에도 적용한다. 비유를 용어처럼 쓰지 않는다.
- **RL 용어는 번역하지 않고 영어 그대로 쓴다.** 직역한 용어는 어색하고 논문과 대조하기도 어렵다. 제목에도 적용한다. Demo, Implementation, References 제목도 영어로 둔다.
  - 영어로 쓰는 말: discount factor(할인율 ✗), step size / learning rate(학습률 ✗), value function, state value, action value, Q-value(행동 가치 ✗), optimal policy, optimal value, behaviour policy, target, bootstrap, baseline, advantage, return, episode, rollout, trajectory, replay buffer, target network, function approximation(함수 근사 ✗), overestimation(과대평가 ✗), maximization bias(최대화 편향 ✗), importance sampling(중요도 표집 ✗), TD error(TD 오차 ✗), eligibility trace(적격 흔적 ✗), policy gradient(정책 경사 ✗), exploration / exploitation, contraction(축약 사상 ✗), fixed point(고정점 ✗), stochastic approximation(확률적 근사 ✗), tabular(표 기반 ✗), model-based, on-policy, off-policy, offline RL, reward model, preference
  - 수학과 머신러닝 용어도 영어로 쓴다: sample(표본 ✗), noise(잡음 ✗), feature(특징 ✗), transition(전이 ✗), dynamics(동역학 ✗), terminal state(종료 상태 ✗), objective(목적함수 ✗), operator(연산자 ✗), projection(투영 ✗), deterministic / stochastic, planning, replanning, search, layer, forward pass / backward pass(순전파 / 역전파 ✗), gradient descent, supervised learning, convex / concave, local optimum, chain rule, Lagrange multiplier, token
  - 한국어로 쓰는 말: 이미 일상적으로 쓰는 상태, 행동, 보상, 정책, 학습, 신경망, 가중치, 기울기, 손실, 분산, 편향, 기댓값, 확률, 수렴, 난수
  - 한국어 문장이 영어 용어로 시작하면 첫 글자를 대문자로 쓴다: "Latent imagination에서는". 코드 식별자와 수식은 그대로 둔다.
  - 영어 용어를 넣은 문장도 어순과 서술어는 자연스러운 한국어여야 한다.

## 검증

```bash
cd python && pip install -e ".[dev]"
pytest -n auto --cov=rl && ruff check . ../tools && mypy rl
cd ../document && yarn && yarn typecheck
python ../tools/export_golden.py && yarn check:parity   # golden 다시 쓰기, 두 엔진 비교
yarn build                                              # sitemap, 번들, 페이지별 정적 셸
```

화면은 브라우저에서 실제로 확인한다. 두 언어, 밝은 테마와 어두운 테마, 휴대폰 폭에서 보고 데모를 끝까지 학습시켜 본다.

## Git

- 커밋은 종류별로 나눈다(`feat:`, `docs:`, `fix:`, `chore:`). 머지된 브랜치에 이어서 push하지 않는다.
