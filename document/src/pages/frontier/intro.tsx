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
                    want at every step. Many problems offer neither. A maze pays only at the exit, a robot has a pole or a motor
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
                        In {page("rnd", "Curiosity and RND")} the task reward exists but is almost always zero, so the agent pays
                        itself for reaching unfamiliar states until it finds the real reward. In{" "}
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
                        {page("rnd", "Curiosity와 RND")}에서는 과제의 보상이 있기는 하지만 거의 항상 0이다. agent는 진짜 보상을 찾을 때까지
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
                        episode가 유한하고 짧은 답이 그 자체로 좋은 것도 아니므로 discount factor는 1로 둔다. 로봇 제어와 다른 점이 두 가지 있다.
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
                        읽고, hidden layer는 하나이며, 어휘는 열한 개에서 열세 개다. pretraining에서 본 몇 가지 문장 틀이나 덧셈 말고는 아는 것이 없다.
                        attention도 없고, 배운 것을 새 과제에 옮겨 쓰지도 못한다.
                    </p>
                    <p>
                        학습 알고리즘은 모델 구조와 무관하다. sampling, log 확률, KL divergence, 기울기를 계산하는 방법은 transformer에서도
                        같다. 규모에서 나오는 현상은 이 모델로 볼 수 없다. 처음 보는 prompt로의 일반화, 긴 추론 과정, 글을 생성하는 비용이 그런
                        것들이다.
                    </p>
                </>}
            />
        </>
    )
}

export default FrontierIntro
