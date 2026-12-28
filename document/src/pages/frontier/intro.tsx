import {ReactNode} from "react";
import {T, useTr} from "../../libs/i18n";
import {useAlgoNav} from "../../libs/nav";
import {BlockMath, InlineMath} from "../../components/math/Tex";
import Terms from "../../components/math/Terms";

const CHAIN = "\\pi(y \\mid x) = \\prod_{t=1}^{T} \\pi(y_t \\mid x, y_1, \\ldots, y_{t-1})"

const FrontierIntro = () => {
    const t = useTr()
    const {go} = useAlgoNav()
    const page = (slug: string, children: ReactNode) => (
        <button type="button" className="text-[var(--accent)] hover:underline text-left" onClick={() => go(slug)}>
            {children}
        </button>
    )
    return (
        <>
            <T
                en={<p>
                    The earlier sections assume a simulator that behaves like the real system and a reward that says what we
                    want at every step. Many problems offer neither. A maze gives a reward only at the exit, a robot has a pole or a motor
                    that nobody measured exactly, and no formula scores the quality of a paragraph. The pages here treat these
                    three situations. The learning algorithm underneath is PPO or a close relative of it.
                </p>}
                ko={<p>
                    앞의 대분류들은 실제와 똑같이 움직이는 시뮬레이터와, 원하는 것을 스텝마다 알려 주는 보상이 있다고 가정했다. 둘 다 없는
                    문제가 많다. 미로는 출구에서만 보상을 준다. 로봇의 막대 길이나 모터 특성을 정확히 재 둔 사람은 없다. 글 한 문단의 품질을
                    계산하는 공식도 없다. 여기서는 이 세 상황을 다룬다. 바탕에 있는 학습 알고리즘은 PPO이거나 PPO와 아주 가까운 방법이다.
                </p>}
            />

            <h2>{t("Where the Reward Comes From", "보상의 출처")}</h2>
            <T
                en={<>
                    <p>
                        In {page("rnd", "Curiosity and RND")} the task reward exists but is almost always zero, so the agent receives an intrinsic reward for unfamiliar states until it finds the task reward. In{" "}
                        {page("domain_randomization", "Domain Randomization")} the reward is ordinary and the transition
                        probabilities are wrong. Training covers a whole family of them.
                    </p>
                    <p>
                        The other three pages train language models. {page("rlhf", "RLHF")} learns a reward function from human
                        comparisons and then maximizes it. {page("dpo", "DPO")} uses the same comparisons and skips the reward
                        function. {page("grpo", "GRPO")} is meant for tasks such as arithmetic or programming, where a program can
                        decide whether an answer is right.
                    </p>
                </>}
                ko={<>
                    <p>
                        {page("rnd", "Curiosity와 RND")}에서는 과제의 보상이 있기는 하지만 거의 항상 0이다. Agent는 진짜 보상을 찾을 때까지
                        낯선 상태에 도달한 것에 스스로 보상을 준다. {page("domain_randomization", "Domain Randomization")}에서는 보상은
                        평범하고 transition probability가 틀려 있다. 그래서 transition probability를 여러 가지로 바꿔 가며 학습한다.
                    </p>
                    <p>
                        나머지 세 페이지는 언어 모델을 학습시킨다. {page("rlhf", "RLHF")}는 사람이 비교한 데이터로 reward function을 배운 다음 그 값을
                        높인다. {page("dpo", "DPO")}는 같은 데이터를 쓰되 reward function을 따로 만들지 않는다. {page("grpo", "GRPO")}는 산수나
                        프로그래밍처럼 답이 맞는지 프로그램으로 확인할 수 있는 과제에 쓴다.
                    </p>
                </>}
            />
            <h3>{t("Three objectives", "세 가지 objective")}</h3>
            <T
                en={<p>
                    Written side by side, the problems differ in one place of the usual objective{" "}
                    <InlineMath math="\mathbb{E}[\sum_t \gamma^t r_t]"/>:
                </p>}
                ko={<p>
                    세 문제를 나란히 적으면 보통의 objective <InlineMath math="\mathbb{E}[\sum_t \gamma^t r_t]"/>에서 한 곳씩 다르다.
                </p>}
            />
            <BlockMath math="\begin{gathered} \text{exploration:} \quad \max_\pi\; \mathbb{E}_\pi\Big[\sum_t \gamma^t \big(r_t + c\, r^{\mathrm{int}}_t\big)\Big] \\[4pt] \text{uncertain dynamics:} \quad \max_\pi\; \mathbb{E}_{\xi \sim P}\, \mathbb{E}_{\pi, p_\xi}\Big[\sum_t \gamma^t r_t\Big] \\[4pt] \text{language model:} \quad \max_\pi\; \mathbb{E}_{y \sim \pi}\big[r(x, y)\big] - \beta\, \mathrm{KL}(\pi \,\|\, \pi_{\mathrm{ref}}) \end{gathered}"/>
            <Terms items={[
                ["\\pi", t("policy", "정책")],
                ["r_t", t("reward of the task at time t", "시각 t에 과제가 주는 보상")],
                ["\\gamma", "discount factor"],
                ["r^{\\mathrm{int}}_t", <T en={<><strong>new term</strong>: intrinsic reward, large in unfamiliar states</>} ko={<><strong>새로 추가된 항</strong>. intrinsic reward. 낯선 상태에서 크다</>}/>],
                ["c", <T en={<><strong>new term</strong>: weight of the intrinsic reward</>} ko={<><strong>새로 추가된 항</strong>. intrinsic reward의 가중치</>}/>],
                ["\\xi, P", <T en={<><strong>new term</strong>: physical constants of one simulated system, and the distribution they are drawn from</>} ko={<><strong>새로 추가된 항</strong>. 시뮬레이션한 시스템 하나의 물리 상수와, 그 상수를 뽑는 분포</>}/>],
                ["p_\\xi", <T en={<><strong>new term</strong>: transition probabilities of the system with constants ξ</>} ko={<><strong>새로 추가된 항</strong>. 상수가 ξ인 시스템의 transition probability</>}/>],
                ["r(x, y)", <T en={<><strong>new term</strong>: reward of the answer y to the prompt x, from a reward model or a verifier</>} ko={<><strong>새로 추가된 항</strong>. prompt x에 대한 답 y의 보상. Reward model이나 verifier가 매긴다</>}/>],
                ["\\pi_{\\mathrm{ref}}", t("model before training", "학습하기 전의 모델")],
                ["\\beta", <T en={<><strong>new term</strong>: weight of the KL penalty</>} ko={<><strong>새로 추가된 항</strong>. KL penalty의 가중치</>}/>],
                ["\\mathrm{KL}", t("KL divergence, defined below", "KL divergence. 아래에서 정의한다")],
            ]}/>
            <T
                en={<p>
                    The first line changes the reward, the second the distribution of environments, and the third limits the
                    policy. How rare a sparse reward can be is easy to compute. If a goal needs ten particular moves in a
                    row and there are four moves, a uniformly random policy finds it with probability{" "}
                    <InlineMath math="4^{-10} \approx 9.5 \cdot 10^{-7}"/> per attempt. In 1,000 attempts the chance of a
                    single success is about 0.1%. Until that success every return is 0, and so is every policy gradient
                    estimate.
                </p>}
                ko={<p>
                    첫 줄은 보상을, 둘째 줄은 환경의 분포를 바꾸고, 셋째 줄은 정책을 제한한다. Sparse reward가 얼마나 드문지는 쉽게 계산할 수 있다. 목표에 닿으려면 정해진 이동 열 번을
                    연달아 해야 하고 이동은 네 가지라고 하자. 균등하게 무작위로 움직이는 정책이 한 번의 시도에서 성공할 확률은{" "}
                    <InlineMath math="4^{-10} \approx 9.5 \cdot 10^{-7}"/>이다. 1,000번 시도해도 한 번이라도 성공할 확률은 약 0.1%다. 성공하기 전에는
                    return이 모두 0이고, policy gradient 추정값도 0이다.
                </p>}
            />

            <h2>{t("Pages in This Section", "이 대분류의 페이지")}</h2>
            <T
                en={<table>
                    <thead><tr><th>Page</th><th>What is missing</th><th>What is used instead</th><th>Demo</th></tr></thead>
                    <tbody>
                    <tr><td>{page("rnd", "Curiosity and RND")}</td><td>frequent reward</td><td>novelty bonus</td><td>six-room maze</td></tr>
                    <tr><td>{page("domain_randomization", "Domain Randomization")}</td><td>exact physics</td><td>a distribution over physics</td><td>cart-pole with unknown pole</td></tr>
                    <tr><td>{page("rlhf", "RLHF")}</td><td>reward function</td><td>reward model fitted to comparisons</td><td>toy sentences</td></tr>
                    <tr><td>{page("dpo", "DPO")}</td><td>reward function</td><td>the comparisons themselves</td><td>toy sentences</td></tr>
                    <tr><td>{page("grpo", "GRPO")}</td><td>graded reward, value network</td><td>verifier, group average</td><td>one-digit addition</td></tr>
                    </tbody>
                </table>}
                ko={<table>
                    <thead><tr><th>페이지</th><th>없는 것</th><th>대신 쓰는 것</th><th>Demo</th></tr></thead>
                    <tbody>
                    <tr><td>{page("rnd", "Curiosity와 RND")}</td><td>자주 나오는 보상</td><td>novelty bonus</td><td>방 여섯 개짜리 미로</td></tr>
                    <tr><td>{page("domain_randomization", "Domain Randomization")}</td><td>정확한 물리 상수</td><td>물리 상수의 분포</td><td>막대 길이를 모르는 cart-pole</td></tr>
                    <tr><td>{page("rlhf", "RLHF")}</td><td>reward function</td><td>비교 데이터로 학습한 reward model</td><td>toy sentence</td></tr>
                    <tr><td>{page("dpo", "DPO")}</td><td>reward function</td><td>비교 데이터 자체</td><td>toy sentence</td></tr>
                    <tr><td>{page("grpo", "GRPO")}</td><td>단계별 점수, value network</td><td>verifier, group 평균</td><td>한 자리 덧셈</td></tr>
                    </tbody>
                </table>}
            />
            <h3>{t("What each method assumes", "방법마다 필요한 가정")}</h3>
            <div className="overflow-x-auto">
                <table>
                    <thead><tr><th>{t("Method", "방법")}</th><th>{t("Given", "주어진 것")}</th><th>{t("Assumption", "가정")}</th><th>{t("Fails when", "실패하는 경우")}</th></tr></thead>
                    <tbody>
                    <tr>
                        <td>RND</td>
                        <td>{t("an environment to explore", "탐색할 환경")}</td>
                        <td>{t("unfamiliar states are worth visiting", "낯선 상태는 가 볼 가치가 있다")}</td>
                        <td>{t("the observation contains noise that never becomes familiar", "관측에 아무리 봐도 익숙해지지 않는 noise가 있다")}</td>
                    </tr>
                    <tr>
                        <td>Domain randomization</td>
                        <td>{t("a simulator whose constants can be set", "상수를 바꿀 수 있는 시뮬레이터")}</td>
                        <td>{t("the real system lies inside the training range", "실제 시스템이 학습 범위 안에 있다")}</td>
                        <td>{t("the difference is in something that is not randomized, or the range is so wide that the policy becomes cautious", "바꾸지 않은 요소에서 차이가 나거나, 범위가 너무 넓어 정책이 지나치게 조심스러워진다")}</td>
                    </tr>
                    <tr>
                        <td>RLHF</td>
                        <td>{t("comparisons, and samples of the current model", "비교 데이터와 현재 모델의 sample")}</td>
                        <td>{t("preferences follow a scalar reward", "선호가 스칼라 보상 하나로 설명된다")}</td>
                        <td>{t("the policy finds answers that the reward model overrates", "Reward model이 지나치게 높게 매기는 답을 정책이 찾아낸다")}</td>
                    </tr>
                    <tr>
                        <td>DPO</td>
                        <td>{t("comparisons only", "비교 데이터만")}</td>
                        <td>{t("as RLHF, and comparisons that resemble the answers of the model", "RLHF와 같고, 비교 데이터가 모델이 내는 답과 비슷하다")}</td>
                        <td>{t("the model moves far from the compared answers", "모델이 비교한 답들에서 멀어진다")}</td>
                    </tr>
                    <tr>
                        <td>GRPO</td>
                        <td>{t("a program that checks answers", "답을 확인하는 프로그램")}</td>
                        <td>{t("some answers in a group are right and some wrong", "한 group 안에 맞은 답과 틀린 답이 섞여 있다")}</td>
                        <td>{t("all rewards in the group are equal, which gives no gradient", "Group의 보상이 모두 같으면 기울기가 없다")}</td>
                    </tr>
                    </tbody>
                </table>
            </div>
            <T
                en={<p>
                    The last row can be made concrete. With 8 answers per question and a probability <InlineMath math="p"/>{" "}
                    of a right answer, the group contains both kinds with probability{" "}
                    <InlineMath math="1 - p^8 - (1-p)^8"/>. This is 0.99 for <InlineMath math="p = 0.5"/>, 0.57 for{" "}
                    <InlineMath math="p = 0.1"/>, and 0.08 for <InlineMath math="p = 0.01"/>. A question that is far too
                    hard for the model teaches it almost nothing.
                </p>}
                ko={<p>
                    마지막 줄은 숫자로 확인할 수 있다. 질문마다 답을 8개 뽑고 맞을 확률이 <InlineMath math="p"/>이면, 한 group에 맞은 답과 틀린 답이 모두 있을 확률은{" "}
                    <InlineMath math="1 - p^8 - (1-p)^8"/>이다. <InlineMath math="p = 0.5"/>이면 0.99,{" "}
                    <InlineMath math="p = 0.1"/>이면 0.57, <InlineMath math="p = 0.01"/>이면 0.08이다. 모델에게 지나치게 어려운 질문에서는 배우는 것이
                    거의 없다.
                </p>}
            />
            <h3>{t("Reading order", "읽는 순서")}</h3>
            <T
                en={<p>
                    RND and Domain Randomization can be read independently of each other once PPO is familiar. The language
                    pages build on each other: RLHF defines the preference model and the penalized objective, DPO solves the
                    same objective in closed form, and GRPO returns to policy gradients with a different baseline. The next
                    two sections are the background for these three.
                </p>}
                ko={<p>
                    RND와 Domain Randomization은 PPO를 알면 어느 것부터 읽어도 된다. 언어 모델 페이지는 순서대로 읽는 것이 좋다. RLHF에서 preference model과
                    penalty가 붙은 objective를 정의하고, DPO는 같은 objective의 closed form 해를 쓴다. GRPO는 baseline을 바꾼 policy gradient로
                    돌아간다. 다음 두 절은 이 세 페이지의 배경이다.
                </p>}
            />

            <h2>{t("Text Generation as an MDP", "MDP로 본 문장 생성")}</h2>
            <T
                en={<>
                    <p>
                        A language model fits the MDP framework directly. The state is the prompt together with the tokens written so
                        far, an action appends one token, and the transition is deterministic. The episode ends with an end token. The
                        reward usually arrives once, for the finished answer. The model is the policy, and the probability of an
                        answer is a product over its tokens:
                    </p>
                    <BlockMath math={CHAIN}/>
                    <Terms items={[
                        ["x", "prompt"],
                        ["y = (y_1, \\ldots, y_T)", "answer, a sequence of T tokens that ends with the end token"],
                        ["\\pi(y_t \\mid \\cdot)", "probability the model gives to the next token, a softmax over the vocabulary"],
                        ["\\pi(y \\mid x)", "probability of the whole answer"],
                    ]}/>
                    <p>
                        The discount factor is 1, since episodes are finite and a short answer is not better in itself. Two things
                        differ from robot control. The policy starts out as a pretrained model that already produces sensible text, so
                        training is a small correction and must not destroy what is there. And the action space has as many elements as
                        the vocabulary, tens of thousands in a real model.
                    </p>
                    <p>
                        The KL divergence measures how far the trained policy <InlineMath math="\pi"/> has moved from its starting
                        point <InlineMath math="\pi_{\mathrm{ref}}"/>:
                    </p>
                    <BlockMath math="\mathrm{KL}(\pi \,\|\, \pi_{\mathrm{ref}}) = \mathbb{E}_{y \sim \pi}\!\left[\log \frac{\pi(y \mid x)}{\pi_{\mathrm{ref}}(y \mid x)}\right]"/>
                    <Terms items={[
                        ["\\pi", "policy being trained"],
                        ["\\pi_{\\mathrm{ref}}", "reference model, a frozen copy of the policy before training"],
                        ["x, y", "prompt and answer"],
                        ["\\mathbb{E}_{y \\sim \\pi}", "average over answers sampled from the policy"],
                    ]}/>
                    <p>
                        It is zero when the two models agree and is measured in nats here. The demos plot its Monte Carlo estimate.
                    </p>
                </>}
                ko={<>
                    <p>
                        언어 모델은 MDP로 바로 옮길 수 있다. 상태는 prompt와 지금까지 쓴 token이고, 행동은 token 하나를 덧붙이는 것이며, transition은 deterministic하다. EOS token이 나오면 episode가 끝난다. 보상은 대개 완성된 답에 한 번만 주어진다. 모델이 곧 정책이고, 답 하나의
                        확률은 token별 확률의 곱이다.
                    </p>
                    <BlockMath math={CHAIN}/>
                    <Terms items={[
                        ["x", "prompt"],
                        ["y = (y_1, \\ldots, y_T)", "token T개로 된 답. EOS token으로 끝난다"],
                        ["\\pi(y_t \\mid \\cdot)", "모델이 다음 token에 주는 확률. 어휘 전체에 대한 softmax다"],
                        ["\\pi(y \\mid x)", "답 전체의 확률"],
                    ]}/>
                    <p>
                        Episode가 유한하고 짧은 답이 그 자체로 좋은 것도 아니므로 discount factor는 1로 둔다. 로봇 제어와 다른 점이 두 가지 있다.
                        첫째, 정책은 이미 그럴듯한 글을 쓰는 pretrained model에서 출발한다. 학습은 작은 수정이어야 하고, 원래 있던 능력을 망가뜨리면 안
                        된다. 둘째, 행동의 수가 어휘 크기와 같다. 실제 모델에서는 수만 개다.
                    </p>
                    <p>
                        학습한 정책 <InlineMath math="\pi"/>가 출발점 <InlineMath math="\pi_{\mathrm{ref}}"/>에서 얼마나 멀어졌는지는 KL
                        divergence로 잰다.
                    </p>
                    <BlockMath math="\mathrm{KL}(\pi \,\|\, \pi_{\mathrm{ref}}) = \mathbb{E}_{y \sim \pi}\!\left[\log \frac{\pi(y \mid x)}{\pi_{\mathrm{ref}}(y \mid x)}\right]"/>
                    <Terms items={[
                        ["\\pi", "학습하는 정책"],
                        ["\\pi_{\\mathrm{ref}}", "reference model. 학습하기 전의 정책을 고정해 둔 사본이다"],
                        ["x, y", "prompt와 답"],
                        ["\\mathbb{E}_{y \\sim \\pi}", "정책에서 뽑은 답에 대한 평균"],
                    ]}/>
                    <p>
                        두 모델이 같으면 0이고, 여기서는 nat 단위로 잰다. 데모의 그래프는 sample로 구한 추정값이다.
                    </p>
                </>}
            />
            <h3>{t("The effect of the KL weight", "KL 가중치의 효과")}</h3>
            <T
                en={<p>
                    For a fixed prompt the penalized objective can be solved exactly. Define{" "}
                    <InlineMath math="\pi^*(y) = \pi_{\mathrm{ref}}(y)\, e^{r(y)/\beta} / Z"/>, where <InlineMath math="Z"/>{" "}
                    is the sum that makes the probabilities add up to 1. Inserting{" "}
                    <InlineMath math="r(y) = \beta \log \pi^*(y) - \beta \log \pi_{\mathrm{ref}}(y) + \beta \log Z"/> into
                    the objective gives
                </p>}
                ko={<p>
                    Prompt 하나를 고정하면 penalty가 붙은 objective를 정확히 풀 수 있다.{" "}
                    <InlineMath math="\pi^*(y) = \pi_{\mathrm{ref}}(y)\, e^{r(y)/\beta} / Z"/>로 정의한다.{" "}
                    <InlineMath math="Z"/>는 확률의 합을 1로 만드는 값이다. 여기서 얻는{" "}
                    <InlineMath math="r(y) = \beta \log \pi^*(y) - \beta \log \pi_{\mathrm{ref}}(y) + \beta \log Z"/>를
                    objective에 넣는다.
                </p>}
            />
            <BlockMath math="\begin{gathered} \mathbb{E}_{y \sim \pi}[r(y)] - \beta\, \mathbb{E}_{y \sim \pi}\!\left[\log \frac{\pi(y)}{\pi_{\mathrm{ref}}(y)}\right] = \beta \log Z - \beta\, \mathbb{E}_{y \sim \pi}\!\left[\log \frac{\pi(y)}{\pi^*(y)}\right] \\[4pt] = \beta \log Z - \beta\, \mathrm{KL}(\pi \,\|\, \pi^*) \end{gathered}"/>
            <Terms items={[
                ["r(y)", t("reward of the answer y", "답 y의 보상")],
                ["\\pi^*", <T en={<><strong>new term</strong>: policy that maximizes the penalized objective</>} ko={<><strong>새로 추가된 항</strong>. penalty가 붙은 objective를 최대로 만드는 정책</>}/>],
                ["Z", <T en={<><strong>new term</strong>: normalizing sum, which does not depend on π</>} ko={<><strong>새로 추가된 항</strong>. 정규화하는 합. π와 무관하다</>}/>],
                ["\\pi, \\pi_{\\mathrm{ref}}", t("policy being trained and reference model", "학습하는 정책과 reference model")],
                ["\\beta", t("weight of the KL penalty", "KL penalty의 가중치")],
                ["\\mathbb{E}_{y \\sim \\pi}", t("average over answers sampled from π", "π에서 뽑은 답에 대한 평균")],
            ]}/>
            <T
                en={<p>
                    The KL divergence is never negative and is zero only for equal distributions, so{" "}
                    <InlineMath math="\pi^*"/> is the unique maximum. Take three possible answers with reference
                    probabilities 0.5, 0.3, 0.2 and rewards 0, 1, 2:
                </p>}
                ko={<p>
                    KL divergence는 음수가 될 수 없고 두 분포가 같을 때만 0이다. 따라서 <InlineMath math="\pi^*"/>가 유일한 최댓점이다. 가능한 답이 셋이고
                    reference 확률이 0.5, 0.3, 0.2, 보상이 0, 1, 2라고 하자.
                </p>}
            />
            <div className="overflow-x-auto">
                <table>
                    <thead><tr><th><InlineMath math="\beta"/></th><th>{t("Optimal probabilities", "최적 확률")}</th><th>{t("Mean reward", "평균 보상")}</th><th>{t("KL (nats)", "KL (nat)")}</th></tr></thead>
                    <tbody>
                    <tr><td><InlineMath math="\infty"/></td><td>0.500, 0.300, 0.200</td><td>0.70</td><td>0</td></tr>
                    <tr><td>10</td><td>0.465, 0.308, 0.227</td><td>0.76</td><td>0.003</td></tr>
                    <tr><td>1</td><td>0.179, 0.292, 0.529</td><td>1.35</td><td>0.323</td></tr>
                    <tr><td>0.2</td><td>0.000, 0.010, 0.990</td><td>1.99</td><td>1.548</td></tr>
                    </tbody>
                </table>
            </div>
            <T
                en={<p>
                    A small <InlineMath math="\beta"/> gives the highest reward and a policy that always writes the same
                    answer. That is harmless if the reward is right. If it comes from a reward model with errors, the same
                    mechanism concentrates the policy on the answers with the largest errors, and <InlineMath math="\beta"/>{" "}
                    limits the damage.
                </p>}
                ko={<p>
                    작은 <InlineMath math="\beta"/>에서는 보상이 가장 높지만 정책이 늘 같은 답만 쓴다. 보상이 정확하면 문제가 없다. 오차가 있는 reward model의 보상이라면
                    정책은 같은 이유로 오차가 가장 큰 답에 몰린다. <InlineMath math="\beta"/>는 그 피해를 줄인다.
                </p>}
            />

            <h2>{t("The Toy Language Model", "Toy language model")}</h2>
            <T
                en={<>
                    <p>
                        The three language pages train a real autoregressive model in the browser, and it is a toy. It reads at most
                        the last eight tokens, has one hidden layer and a vocabulary of eleven to thirteen tokens. It knows no language beyond the
                        few sentence patterns or additions it was pretrained on. There is no attention and no transfer to new tasks.
                    </p>
                    <p>
                        The training algorithms do not depend on the architecture. Sampling, log-probabilities, KL divergence, and
                        gradients are computed in the same way for a transformer. What the toy cannot show is anything that comes from
                        scale: generalization to new prompts, long chains of reasoning, or the cost of generating text.
                    </p>
                </>}
                ko={<>
                    <p>
                        언어 모델을 다루는 세 페이지는 autoregressive model을 브라우저에서 정말로 학습시킨다. 다만 toy model이다. 많아야 최근 token 여덟 개만
                        읽고, hidden layer는 하나이며, 어휘는 열한 개에서 열세 개다. Pretraining에서 본 몇 가지 문장 틀이나 덧셈 말고는 아는 것이 없다.
                        Attention도 없고, 배운 것을 새 과제에 옮겨 쓰지도 못한다.
                    </p>
                    <p>
                        학습 알고리즘은 모델 구조와 무관하다. Sampling, log 확률, KL divergence, 기울기를 계산하는 방법은 transformer에서도
                        같다. 규모에서 나오는 현상은 이 모델로 볼 수 없다. 처음 보는 prompt로의 일반화, 긴 추론 과정, 글을 생성하는 비용이 그런
                        것들이다.
                    </p>
                </>}
            />
        </>
    )
}

export default FrontierIntro
