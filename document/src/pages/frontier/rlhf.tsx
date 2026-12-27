import {T, useTr} from "../../libs/i18n";
import {BlockMath, InlineMath} from "../../components/math/Tex";
import Terms from "../../components/math/Terms";
import Proof from "../../components/Proof";
import Pseudocode from "../../components/Pseudocode";
import Source from "../../components/Source";
import TrainingLab from "../../components/lab/TrainingLab";
import {StringsScene} from "../../components/lab/scenes_frontier";
import {WORDS} from "../../libs/rl/algorithms/frontier/common";
import {WORD_COLORS} from "./toy";
import Ref from "./Ref";
import python from "../../../../python/rl/frontier/rlhf.py?raw";
import typescript from "../../libs/rl/algorithms/frontier/rlhf.ts?raw";

const PSEUDOCODE = `pi_ref = language model after supervised training
pairs  = sample two answers per prompt from pi_ref, ask which is better          # 1
fit r_phi: minimize -log sigmoid(r_phi(y_w) - r_phi(y_l)) over the pairs         # 2
pi = copy of pi_ref;  V = critic
repeat:
    sample answers y from pi, token by token
    reward[t] = -beta * (log pi(y_t) - log pi_ref(y_t))                          # 3
    reward[last token] += r_phi(y)                                               # 4
    A = GAE(reward, V) with gamma = 1
    for a few epochs: clipped PPO step on pi, regression step on V               # 5
stop when a held-out judgement, not r_phi, no longer improves                    # 6`

const BT = "P(y \\succ y') = \\sigma\\big(r(y) - r(y')\\big) = \\frac{e^{r(y)}}{e^{r(y)} + e^{r(y')}}"
const RM = "L(\\phi) = -\\,\\mathbb{E}_{(x,\\, y_w,\\, y_l)}\\Big[\\log \\sigma\\big(r_\\phi(x, y_w) - r_\\phi(x, y_l)\\big)\\Big]"
const OBJ = "J(\\pi) = \\mathbb{E}_{y \\sim \\pi(\\cdot \\mid x)}\\big[r_\\phi(x, y)\\big] - \\beta\\, \\mathrm{KL}\\big(\\pi(\\cdot \\mid x) \\,\\|\\, \\pi_{\\mathrm{ref}}(\\cdot \\mid x)\\big)"
const OPT = "\\pi^*(y \\mid x) = \\frac{1}{Z(x)}\\, \\pi_{\\mathrm{ref}}(y \\mid x)\\, e^{r_\\phi(x, y)/\\beta}, \\qquad Z(x) = \\sum_y \\pi_{\\mathrm{ref}}(y \\mid x)\\, e^{r_\\phi(x, y)/\\beta}"
const TOKEN = "\\tilde r_t = -\\beta \\log \\frac{\\pi(y_t \\mid x, y_{<t})}{\\pi_{\\mathrm{ref}}(y_t \\mid x, y_{<t})} + \\mathbb{1}[t = T]\\; r_\\phi(x, y)"
const GAO = "R(d) = d\\,(\\alpha - \\beta_{\\mathrm{RL}} \\log d), \\qquad d = \\sqrt{\\mathrm{KL}(\\pi \\,\\|\\, \\pi_{\\mathrm{ref}})}"
const STEP1 = "r(y) = \\beta \\log \\frac{\\pi^*(y)}{\\pi_{\\mathrm{ref}}(y)} + \\beta \\log Z"
const STEP2 = "\\begin{gathered} J(\\pi) = \\sum_y \\pi(y)\\Big[r(y) - \\beta \\log \\frac{\\pi(y)}{\\pi_{\\mathrm{ref}}(y)}\\Big] \\\\[4pt] = \\sum_y \\pi(y)\\Big[\\beta \\log Z - \\beta \\log \\frac{\\pi(y)}{\\pi^*(y)}\\Big] = \\beta \\log Z - \\beta\\, \\mathrm{KL}(\\pi \\,\\|\\, \\pi^*) \\end{gathered}"

const RlhfPage = () => {
    const t = useTr()
    return (
        <>
            <T
                en={<p>
                    Nobody can write down a formula for a good summary or a helpful reply, but people can say which of two texts they
                    prefer. Reinforcement learning from human feedback fits a reward function to such comparisons and then trains the
                    language model against it. Christiano et al. (2017) used it for Atari games and simulated robots, Stiennon et al. (2020) for summaries, and Ouyang et al. (2022) to turn GPT-3 into InstructGPT, a model that follows instructions.
                </p>}
                ko={<p>
                    좋은 요약이나 도움이 되는 답을 공식으로 쓸 수 있는 사람은 없다. 두 글 중 어느 쪽이 나은지는 말할 수 있다. Reinforcement learning from human feedback(RLHF)은 이런 비교 데이터로 reward function을 학습하고, 그 보상으로 언어 모델을 학습시킨다. Christiano et al.(2017)은 Atari
                    게임과 시뮬레이션 로봇에, Stiennon et al.(2020)은 요약에 썼고, Ouyang et al.(2022)은 GPT-3를 지시를 따르는 모델인 InstructGPT로 만드는 데 썼다.
                </p>}
            />

            <h2>{t("A Reward Model from Comparisons", "비교 데이터로 학습하는 reward model")}</h2>
            <T
                en={<>
                    <p>
                        Absolute grades from different people are hard to combine. Comparisons are more consistent, and the
                        Bradley-Terry model (1952) connects them to a score. Each item has a hidden value, and the item with the larger value
                        wins more often:
                    </p>
                    <BlockMath math={BT}/>
                    <Terms items={[
                        ["y, y'", "two answers to the same prompt"],
                        ["y \\succ y'", "the annotator prefers y"],
                        ["r(y)", "hidden score of the answer"],
                        ["\\sigma(z) = 1/(1 + e^{-z})", "logistic function"],
                    ]}/>
                    <p>
                        A network that outputs one number per answer can be trained by maximum likelihood. This is logistic regression on
                        differences of scores:
                    </p>
                    <BlockMath math={RM}/>
                    <Terms items={[
                        ["x", "prompt"],
                        ["y_w, y_l", "preferred and dispreferred answer"],
                        ["r_\\phi", <><strong>new term</strong>: reward model with parameters φ</>],
                        ["\\sigma", "logistic function"],
                        ["\\mathbb{E}", "average over the collected comparisons"],
                    ]}/>
                    <p>
                        Comparisons determine the score only up to a constant, since adding the same number to both answers changes
                        nothing. The scale is determined, and it expresses how consistent the annotators are.
                    </p>
                </>}
                ko={<>
                    <p>
                        여러 사람이 매긴 절대 점수는 합치기 어렵다. 비교는 더 일관되고, Bradley-Terry 모델(1952)이 비교를 점수와 이어 준다. 대상마다 숨은
                        값이 있고, 값이 큰 쪽이 더 자주 이긴다고 본다.
                    </p>
                    <BlockMath math={BT}/>
                    <Terms items={[
                        ["y, y'", "같은 prompt에 대한 두 답"],
                        ["y \\succ y'", "평가자가 y를 더 좋아한다"],
                        ["r(y)", "답의 숨은 점수"],
                        ["\\sigma(z) = 1/(1 + e^{-z})", "logistic 함수"],
                    ]}/>
                    <p>
                        답마다 숫자 하나를 내는 신경망을 maximum likelihood로 학습시킬 수 있다. 점수 차이에 대한 logistic regression이다.
                    </p>
                    <BlockMath math={RM}/>
                    <Terms items={[
                        ["x", "prompt"],
                        ["y_w, y_l", "preferred 답과 dispreferred 답"],
                        ["r_\\phi", <><strong>새로 추가된 항</strong>. 파라미터가 φ인 reward model</>],
                        ["\\sigma", "logistic 함수"],
                        ["\\mathbb{E}", "모은 비교 데이터에 대한 평균"],
                    ]}/>
                    <p>
                        두 답의 점수에 같은 수를 더해도 달라지는 것이 없으므로, 비교 데이터로는 점수를 상수 차이까지만 정할 수 있다. 점수의 크기는
                        정해진다. 평가자들의 판단이 얼마나 일관되는지가 크기로 나타난다.
                    </p>
                </>}
            />

            <h2>{t("The KL-Regularized Objective", "KL-regularized objective")}</h2>
            <T
                en={<>
                    <p>
                        The reward model has only seen text that resembles the output of the starting model. Far away from it the scores
                        are arbitrary, and an optimizer will find the arbitrary high ones. The objective therefore penalizes the distance:
                    </p>
                    <BlockMath math={OBJ}/>
                    <Terms items={[
                        ["\\pi", "language model being trained"],
                        ["\\pi_{\\mathrm{ref}}", "reference model, frozen after supervised training"],
                        ["r_\\phi(x, y)", "learned reward of answer y to prompt x"],
                        ["\\beta", <><strong>new term</strong>: weight of the KL divergence, in units of reward per nat</>],
                        ["\\mathrm{KL}(\\cdot \\| \\cdot)", "Kullback-Leibler divergence between the two distributions of answers"],
                    ]}/>
                    <p>
                        For a fixed reward this problem can be solved exactly (proof below). The optimal policy is the reference, reweighted
                        exponentially:
                    </p>
                    <BlockMath math={OPT}/>
                    <Terms items={[
                        ["\\pi^*", "policy that maximizes J"],
                        ["\\pi_{\\mathrm{ref}}(y \\mid x)", "probability of the answer under the reference model"],
                        ["r_\\phi(x, y)/\\beta", "reward in units of β"],
                        ["Z(x)", "normalizing constant, a sum over all possible answers"],
                    ]}/>
                    <p>
                        An answer that is impossible under the reference stays impossible. As <InlineMath math="\beta \to \infty"/> nothing
                        changes, and as <InlineMath math="\beta \to 0"/> all probability moves to the answers with the highest score. The sum in{" "}
                        <InlineMath math="Z(x)"/> runs over all texts, so <InlineMath math="\pi^*"/> cannot be sampled directly.
                        PPO approaches it step by step. DPO uses the same formula in another way.
                    </p>
                </>}
                ko={<>
                    <p>
                        Reward model은 출발 모델이 쓸 법한 글만 봤다. 거기서 멀리 떨어진 글의 점수는 제멋대로이고, 최적화는 우연히 높은 점수를 찾아낸다. 그래서
                        objective에 멀어진 만큼 penalty를 준다.
                    </p>
                    <BlockMath math={OBJ}/>
                    <Terms items={[
                        ["\\pi", "학습하는 언어 모델"],
                        ["\\pi_{\\mathrm{ref}}", "reference model. Supervised learning을 마친 뒤 고정한 것이다"],
                        ["r_\\phi(x, y)", "prompt x에 대한 답 y의 학습된 보상"],
                        ["\\beta", <><strong>새로 추가된 항</strong>. KL divergence 1 nat의 값을 보상 단위로 나타낸 것</>],
                        ["\\mathrm{KL}(\\cdot \\| \\cdot)", "두 모델이 내는 답의 분포 사이의 Kullback-Leibler divergence"],
                    ]}/>
                    <p>
                        보상이 고정되어 있으면 이 문제의 해를 정확히 구할 수 있다(아래 증명). Optimal policy는 reference에 지수 가중치를 곱한 것이다.
                    </p>
                    <BlockMath math={OPT}/>
                    <Terms items={[
                        ["\\pi^*", "J를 최대화하는 정책"],
                        ["\\pi_{\\mathrm{ref}}(y \\mid x)", "reference model에서 그 답이 나올 확률"],
                        ["r_\\phi(x, y)/\\beta", "β를 단위로 잰 보상"],
                        ["Z(x)", "normalizing constant. 가능한 모든 답에 대한 합이다"],
                    ]}/>
                    <p>
                        Reference에서 나올 수 없는 답은 optimal policy에서도 나오지 않는다. <InlineMath math="\beta \to \infty"/>이면 아무것도 바뀌지 않고,{" "}
                        <InlineMath math="\beta \to 0"/>이면 점수가 가장 높은 답에 확률이 모두 몰린다. <InlineMath math="Z(x)"/>는 모든 글에
                        대한 합이라 <InlineMath math="\pi^*"/>에서 바로 sample을 뽑을 수는 없다. PPO는 조금씩 갱신해 여기에 다가간다. DPO는 같은 식을
                        다른 방법으로 쓴다.
                    </p>
                </>}
            />

            <h2>{t("PPO on Token Sequences", "Token sequence에 적용한 PPO")}</h2>
            <T
                en={<>
                    <p>
                        Each token is an action and the text so far is the state. The logarithm of a product is a sum, so the KL
                        penalty splits into one term per token and becomes part of the reward:
                    </p>
                    <BlockMath math={TOKEN}/>
                    <Terms items={[
                        ["\\tilde r_t", "reward that PPO receives for token t"],
                        ["y_t, y_{<t}", "token t, and the tokens before it"],
                        ["\\pi, \\pi_{\\mathrm{ref}}", "policy at the time of sampling, and reference model"],
                        ["\\beta", "weight of the KL penalty"],
                        ["\\mathbb{1}[t = T]", "1 at the last token, otherwise 0"],
                        ["r_\\phi(x, y)", "score of the finished answer"],
                    ]}/>
                    <p>
                        The rest is ordinary PPO with a critic, GAE and <InlineMath math="\gamma = 1"/>. The credit assignment problem is
                        severe: one number at the end has to be distributed over all tokens, and the critic learns to anticipate it.
                    </p>
                </>}
                ko={<>
                    <p>
                        Token 하나가 행동이고 지금까지 쓴 글이 상태다. 곱의 log는 합이므로 KL penalty는 token마다 하나씩의 항으로 나뉘어 보상에 들어간다.
                    </p>
                    <BlockMath math={TOKEN}/>
                    <Terms items={[
                        ["\\tilde r_t", "PPO가 token t에 대해 받는 보상"],
                        ["y_t, y_{<t}", "token t와 그 앞의 token들"],
                        ["\\pi, \\pi_{\\mathrm{ref}}", "sample을 뽑을 때의 정책과 reference model"],
                        ["\\beta", "KL penalty의 가중치"],
                        ["\\mathbb{1}[t = T]", "마지막 token이면 1, 아니면 0"],
                        ["r_\\phi(x, y)", "완성된 답의 점수"],
                    ]}/>
                    <p>
                        나머지는 critic과 GAE를 쓰는 보통의 PPO이고 <InlineMath math="\gamma = 1"/>이다. 마지막에 나오는 숫자 하나를 모든 token에
                        나눠야 하므로 credit assignment가 어렵다. Critic이 이 점수를 미리 예측하는 법을 배운다.
                    </p>
                </>}
            />

            <h2>{t("Reward Over-Optimization", "Reward over-optimization")}</h2>
            <T
                en={<>
                    <p>
                        The reward model is a proxy. While the policy stays close to the reference, raising the proxy raises
                        the true quality as well. Beyond some distance the policy exploits errors of the proxy, and the true quality
                        falls while the proxy keeps rising. Gao, Schulman and Hilton (2022) replaced the human by a large &quot;gold&quot;
                        reward model, so that both could be measured, and found that the gold score is described well by
                    </p>
                    <BlockMath math={GAO}/>
                    <Terms items={[
                        ["R(d)", "change of the gold reward relative to the reference model"],
                        ["d", "square root of the KL divergence from the reference"],
                        ["\\alpha, \\beta_{\\mathrm{RL}}", "fitted constants that depend on the size of the reward model (this β is not the KL weight)"],
                        ["\\pi, \\pi_{\\mathrm{ref}}", "trained policy and reference model"],
                    ]}/>
                    <p>
                        This curve first rises and then falls. Larger reward models and more comparisons move the peak outward. In the demo we know the
                        gold score, because we wrote the annotator, and can watch the two curves separate.
                    </p>
                </>}
                ko={<>
                    <p>
                        Reward model은 진짜 품질을 대신하는 proxy다. 정책이 reference 근처에 있는 동안에는 이 proxy를 높이면 진짜 품질도 오른다. 어느
                        거리를 넘어서면 정책이 proxy의 오류를 이용하기 시작한다. Proxy는 계속 오르는데 진짜 품질은 떨어진다. Gao, Schulman, Hilton(2022)은
                        사람을 커다란 &quot;gold&quot; reward model로 대신해 둘을 모두 쟀고, gold 점수가 다음 식과 잘 맞는다는 것을 보였다.
                    </p>
                    <BlockMath math={GAO}/>
                    <Terms items={[
                        ["R(d)", "reference model에 견준 gold 보상의 변화"],
                        ["d", "reference에서 잰 KL divergence의 제곱근"],
                        ["\\alpha, \\beta_{\\mathrm{RL}}", "reward model의 크기에 따라 달라지는 상수. 데이터에 맞춰 정한다(이 β는 KL 가중치가 아니다)"],
                        ["\\pi, \\pi_{\\mathrm{ref}}", "학습한 정책과 reference model"],
                    ]}/>
                    <p>
                        이 곡선은 올라갔다가 내려온다. Reward model이 크고 비교 데이터가 많을수록 꼭대기가 먼 쪽으로 옮겨 간다. 데모에서는 평가자를 우리가
                        만들었으므로 gold score를 안다. 그래서 두 곡선이 벌어지는 모습을 볼 수 있다.
                    </p>
                </>}
            />

            <h2>{t("Properties and Complexity", "성질과 복잡도")}</h2>
            <T
                en={<ul>
                    <li><strong>What is optimized is the reward model.</strong> The optimum <InlineMath math="\pi^*"/> is optimal for the
                        learned reward. Nothing is guaranteed about what people think of it.</li>
                    <li><strong>Four networks</strong> are held in memory for a real model: policy, reference, reward model, and
                        critic. The reference is as large as the policy. The other two may be smaller.</li>
                    <li><strong>On-policy</strong>: every iteration generates new answers, which dominates the running time.</li>
                    <li><strong>Comparisons can be reused.</strong> They are expensive to collect, but one dataset and one reward model serve many PPO runs.</li>
                    <li><strong>Preferences vary between people.</strong> Bradley-Terry assumes one hidden score, so
                        disagreement between groups is averaged into it.</li>
                </ul>}
                ko={<ul>
                    <li><strong>최적화하는 것은 reward model이다.</strong> <InlineMath math="\pi^*"/>는 학습된 reward에 대해 최적이다. 사람들이 그 결과를
                        어떻게 볼지는 아무것도 보장되지 않는다.</li>
                    <li><strong>신경망 네 개</strong>를 메모리에 올려야 한다. 정책, reference, reward model, critic이다. Reference는 정책과 크기가 같고, 나머지 둘은 더 작아도 된다.</li>
                    <li><strong>On-policy</strong> 방법이다. 매번 새 답을 생성해야 하고, 실행 시간의 대부분이 여기에 든다.</li>
                    <li><strong>비교 데이터는 다시 쓸 수 있다.</strong> 모으는 데 비용이 많이 들지만, 데이터 한 벌과 reward model 하나를 여러 번의 PPO 실행에 쓸 수 있다.</li>
                    <li><strong>Preference는 사람마다 다르다.</strong> Bradley-Terry는 숨은 점수가 하나라고 가정한다. 집단 사이의 의견 차이는 그 안에서
                        평균이 된다.</li>
                </ul>}
            />

            <h2>{t("The Algorithm", "알고리즘")}</h2>
            <T
                en={<p>
                    Two supervised problems come first: the reference model and the reward model. PPO then runs with the combined reward.
                </p>}
                ko={<p>
                    Supervised learning 문제 두 개를 먼저 푼다. Reference model과 reward model이다. 그다음 둘을 합친 보상으로 PPO를 돌린다.
                </p>}
            />
            <Pseudocode code={PSEUDOCODE}/>
            <T
                en={<ol>
                    <li>The answers to compare should come from the model that will be trained. A reward model fitted to other text is
                        already out of its range at the first step.</li>
                    <li>Check the accuracy on comparisons that were not used for training. It stays well below 100% even for a good model, because
                        annotators contradict themselves.</li>
                    <li>The penalty uses the policy that sampled the answer. It is a constant during the PPO epochs and gets no gradient
                        of its own.</li>
                    <li>The reward model scores finished text only. Answers that were cut off at the maximum length need a rule of their own.</li>
                    <li>Compute log-probabilities on exactly the tokens that were sampled, including the end token. A shift by one position is
                        a frequent bug, and training then degrades slowly without an error message.</li>
                    <li>The proxy always looks better the longer you train. Only an independent evaluation shows when to stop.</li>
                </ol>}
                ko={<ol>
                    <li>비교할 답은 앞으로 학습시킬 모델에서 뽑아야 한다. 다른 글로 학습한 reward model은 첫 스텝부터 아는 범위를 벗어난다.</li>
                    <li>정확도는 학습에 쓰지 않은 비교 데이터로 확인한다. 평가자의 판단도 서로 어긋나므로 좋은 모델이라도 100%에 한참 못 미친다.</li>
                    <li>Penalty는 답을 뽑은 정책으로 계산한다. PPO epoch을 도는 동안 상수이고, penalty에서 따로 기울기가 나오지는 않는다.</li>
                    <li>Reward model은 완성된 글만 평가한다. 최대 길이에서 잘린 답을 어떻게 다룰지는 따로 정해야 한다.</li>
                    <li>log 확률은 뽑은 token 그대로에 대해, EOS token까지 넣어 계산한다. 위치가 하나 밀리는 버그가 흔하고, 이때는 오류 없이 학습만 서서히
                        나빠진다.</li>
                    <li>오래 학습할수록 reward model의 점수는 계속 좋아 보인다. 언제 멈출지는 독립된 평가로만 알 수 있다.</li>
                </ol>}
            />

            <Proof title={t("The optimal policy of the KL-regularized objective", "KL-regularized objective의 optimal policy")}>
                <T
                    en={<>
                        <p>
                            Fix a prompt and drop it from the notation. Assume finitely many answers, a finite reward{" "}
                            <InlineMath math="r"/>, and <InlineMath math="\beta > 0"/>. Define{" "}
                            <InlineMath math="\pi^*(y) = \pi_{\mathrm{ref}}(y) e^{r(y)/\beta}/Z"/>. It is a probability distribution by the
                            choice of <InlineMath math="Z"/>.
                        </p>
                        <p><strong>Step 1.</strong> Take the logarithm of the definition and solve for the reward, wherever{" "}
                            <InlineMath math="\pi_{\mathrm{ref}}(y) > 0"/>:</p>
                        <BlockMath math={STEP1}/>
                        <Terms items={[
                            ["r(y)", "reward of answer y"],
                            ["\\pi^*, \\pi_{\\mathrm{ref}}", "candidate for the optimum, and reference"],
                            ["\\beta", "weight of the KL penalty"],
                            ["Z", "normalizing constant, the same for all answers"],
                        ]}/>
                        <p><strong>Step 2.</strong> Insert this into the objective. The reference cancels:</p>
                        <BlockMath math={STEP2}/>
                        <Terms items={[
                            ["J(\\pi)", "objective of an arbitrary policy π"],
                            ["\\pi^*", "the distribution defined above"],
                            ["\\pi_{\\mathrm{ref}}, r, \\beta, Z", "reference, reward, KL weight, normalizing constant"],
                            ["\\mathrm{KL}(\\pi \\| \\pi^*)", "divergence from π to π*"],
                        ]}/>
                        <p>
                            A policy that gives weight to an answer with <InlineMath math="\pi_{\mathrm{ref}}(y) = 0"/> has{" "}
                            <InlineMath math="J = -\infty"/> and can be ignored.
                        </p>
                        <p>
                            <strong>Conclusion.</strong> The first term does not depend on <InlineMath math="\pi"/>. The KL divergence is
                            nonnegative and zero only for equal distributions. So <InlineMath math="\pi^*"/> is the unique maximizer, and the
                            maximum is <InlineMath math="\beta \log Z"/>. <InlineMath math="\blacksquare"/>
                        </p>
                        <p>
                            The proof concerns all distributions over answers. PPO searches within one network by noisy gradient
                            steps and comes with no guarantee of reaching <InlineMath math="\pi^*"/>.
                        </p>
                    </>}
                    ko={<>
                        <p>
                            Prompt 하나를 고정하고 표기에서 뺀다. 답이 유한 개이고, 보상 <InlineMath math="r"/>가 유한하며,{" "}
                            <InlineMath math="\beta > 0"/>이라고 가정한다.{" "}
                            <InlineMath math="\pi^*(y) = \pi_{\mathrm{ref}}(y) e^{r(y)/\beta}/Z"/>로 정의하자. <InlineMath math="Z"/>를 그렇게
                            골랐으므로 확률분포다.
                        </p>
                        <p><strong>1단계.</strong> 정의에 log를 취해 보상에 대해 푼다. <InlineMath math="\pi_{\mathrm{ref}}(y) > 0"/>인 답에서
                            성립한다.</p>
                        <BlockMath math={STEP1}/>
                        <Terms items={[
                            ["r(y)", "답 y의 보상"],
                            ["\\pi^*, \\pi_{\\mathrm{ref}}", "optimal policy의 후보와 reference"],
                            ["\\beta", "KL penalty의 가중치"],
                            ["Z", "normalizing constant. 모든 답에서 같다"],
                        ]}/>
                        <p><strong>2단계.</strong> 이 식을 objective에 넣으면 reference가 지워진다.</p>
                        <BlockMath math={STEP2}/>
                        <Terms items={[
                            ["J(\\pi)", "임의의 정책 π의 objective"],
                            ["\\pi^*", "위에서 정의한 분포"],
                            ["\\pi_{\\mathrm{ref}}, r, \\beta, Z", "reference, 보상, KL 가중치, normalizing constant"],
                            ["\\mathrm{KL}(\\pi \\| \\pi^*)", "π와 π* 사이의 divergence"],
                        ]}/>
                        <p>
                            <InlineMath math="\pi_{\mathrm{ref}}(y) = 0"/>인 답에 확률을 주는 정책은 <InlineMath math="J = -\infty"/>이므로
                            생각하지 않아도 된다.
                        </p>
                        <p>
                            <strong>결론.</strong> 첫 항은 <InlineMath math="\pi"/>와 무관하다. KL divergence는 음수가 아니고 두 분포가 같을 때만
                            0이다. 따라서 <InlineMath math="\pi^*"/>가 유일한 최적해이고 최댓값은 <InlineMath math="\beta \log Z"/>이다.{" "}
                            <InlineMath math="\blacksquare"/>
                        </p>
                        <p>
                            이 증명은 답에 대한 모든 분포를 대상으로 한다. PPO는 신경망 하나가 표현하는 범위 안에서 noise 섞인 기울기로 찾아가므로{" "}
                            <InlineMath math="\pi^*"/>에 도달한다는 보장이 없다.
                        </p>
                    </>}
                />
            </Proof>

            <h2>Demo</h2>
            <T
                en={<>
                    <p>
                        A toy language model has learned sentences such as &quot;please the robot moves slowly&quot;. The simulated
                        annotator likes &quot;safely&quot; and a leading &quot;please&quot;, dislikes &quot;fast&quot;, repeated words, and
                        broken sentences. The best possible gold score is 2.5. The reward model sees only how often each word occurs,
                        so word order is invisible to it. Read the strings as they change. The first picture takes a few seconds, because the
                        language model and the reward model are trained first.
                    </p>
                    <p>
                        With the default <InlineMath math="\beta = 1"/> the gold score rose from between 0.1 and 0.5 to between 0.9 and 1.5 in
                        seven of eight seeds, and stayed there. The eighth ended at 0.5. Other settings:
                    </p>
                    <ul>
                        <li><InlineMath math="\beta = 0"/> removes the penalty. The proxy climbs far beyond its usual range and the
                            strings degenerate to repetitions such as &quot;please please please robot robot&quot;. The gold score ended between −5.5 and −11 in four of
                            five seeds, sometimes after a good phase at the beginning. Seed 5 happened to find the real optimum.</li>
                        <li><InlineMath math="\beta = 0.5"/> is a better compromise most of the time: seven of eight seeds ended between 1.6 and 2.1. In
                            seed 3 the policy moved to strings with a low gold score and ended at −1.7.</li>
                        <li><InlineMath math="\beta = 2"/> is safe and changes little, with scores of 0.6 to 0.9.</li>
                        <li>With 100 <code>pairs</code> and <InlineMath math="\beta = 0.5"/> the reward model is poor, and four of five seeds
                            collapsed.</li>
                    </ul>
                </>}
                ko={<>
                    <p>
                        Toy language model이 &quot;please the robot moves slowly&quot; 같은 문장을 배워 두었다. 가상의 평가자는 &quot;safely&quot;와 맨 앞의
                        &quot;please&quot;를 좋아하고, &quot;fast&quot;, 되풀이된 단어, 문법이 깨진 문장을 싫어한다. Gold score의 최댓값은 2.5다. Reward model은 단어가
                        몇 번 나왔는지만 보므로 단어의 순서를 모른다. 학습하는 동안 바뀌는 문장을 읽어 보면 좋다. 언어 모델과 reward
                        model을 먼저 학습하므로 첫 화면이 나오기까지 몇 초 걸린다.
                    </p>
                    <p>
                        기본값 <InlineMath math="\beta = 1"/>에서는 여덟 seed 중 일곱에서 gold score가 0.1~0.5에서 출발해 0.9~1.5로 올랐고 그대로
                        유지됐다. 나머지 하나는 0.5로 끝났다. 다른 설정의 결과는 다음과 같다.
                    </p>
                    <ul>
                        <li><InlineMath math="\beta = 0"/>이면 penalty가 없다. Reward model의 점수는 평소 범위를 훌쩍 넘어 오르고, 문장은
                            &quot;please please please robot robot&quot;처럼 같은 단어만 되풀이하게 된다. 다섯 seed 중 넷에서 gold score가 −5.5에서 −11 사이로 끝났다. 초반에 잠깐 좋아졌다가 떨어지기도 한다.
                            Seed 5는 우연히 진짜 최적해를 찾았다.</li>
                        <li><InlineMath math="\beta = 0.5"/>는 대체로 더 나은 절충이다. 여덟 seed 중 일곱이 1.6~2.1로 끝났다. Seed 3에서는 정책이 gold score가
                            낮은 문장 쪽으로 옮겨 가 −1.7로 끝났다.</li>
                        <li><InlineMath math="\beta = 2"/>는 안전하지만 거의 바뀌지 않는다. 점수는 0.6~0.9다.</li>
                        <li><code>pairs</code>를 100으로 줄이고 <InlineMath math="\beta = 0.5"/>로 두면 reward model이 부정확해 다섯 seed 중 넷이
                            무너졌다.</li>
                    </ul>
                </>}
            />
            <TrainingLab
                slug="rlhf" fps={10}
                label={t("PPO against a learned reward", "학습된 보상으로 돌리는 PPO")}
                xLabel={{en: "PPO iterations", ko: "PPO 반복"}}
                controls={[
                    {name: "beta", values: [0, 0.5, 1, 2]},
                    {name: "pairs", values: [100, 400, 2000]},
                ]}
                charts={[
                    {
                        title: {en: "Reward per string", ko: "문장당 보상"},
                        series: [
                            {metric: "gold", label: {en: "gold score", ko: "gold score"}},
                            {metric: "proxy", label: {en: "reward model", ko: "reward model"}},
                        ],
                        marks: [{y: 2.5, label: {en: "best gold score", ko: "gold score의 최댓값"}}],
                    },
                    {
                        title: {en: "KL divergence from the reference (nats)", ko: "reference와의 KL divergence (nat)"},
                        series: [{metric: "kl", label: {en: "KL", ko: "KL"}}],
                    },
                ]}
                scene={({frame}) => (
                    <StringsScene strings={frame.arrays.strings} words={WORDS} colors={WORD_COLORS} columns={[
                        {title: "proxy", values: frame.arrays.proxy_scores},
                        {title: "gold", values: frame.arrays.gold_scores},
                    ]}/>
                )}
            />

            <h2>Implementation</h2>
            <T
                en={<p>
                    The toy leaves out a lot. There is no prompt, the annotator is a program that follows Bradley-Terry exactly, and the
                    reward model was made weak on purpose so that over-optimization shows up within seconds. The language model, sampling, and
                    the shared PPO objective are in <code>frontier/common</code>.
                </p>}
                ko={<p>
                    Toy model이라 빠진 것이 많다. Prompt가 없고, 평가자는 Bradley-Terry를 정확히 따르는 프로그램이다. Over-optimization이 몇 초 안에 보이도록 reward model을
                    일부러 약하게 만들었다. 언어 모델, sampling, 여러 페이지가 함께 쓰는 PPO objective는 <code>frontier/common</code>에 있다.
                </p>}
            />
            <Source section="frontier" slug="rlhf" python={python} typescript={typescript}/>

            <h2>References</h2>
            <ul>
                <Ref authors="P. Christiano, J. Leike, T. B. Brown, M. Martic, S. Legg, D. Amodei" title="Deep reinforcement learning from human preferences"
                     href="https://arxiv.org/abs/1706.03741" venue="2017"/>
                <Ref authors="D. M. Ziegler et al." title="Fine-Tuning Language Models from Human Preferences"
                     href="https://arxiv.org/abs/1909.08593" venue="2019"/>
                <Ref authors="N. Stiennon et al." title="Learning to summarize from human feedback"
                     href="https://arxiv.org/abs/2009.01325" venue="NeurIPS 2020"/>
                <Ref authors="L. Ouyang et al." title="Training language models to follow instructions with human feedback"
                     href="https://arxiv.org/abs/2203.02155" venue="2022"/>
                <Ref authors="L. Gao, J. Schulman, J. Hilton" title="Scaling Laws for Reward Model Overoptimization"
                     href="https://arxiv.org/abs/2210.10760" venue="2022"/>
                <Ref authors="J. Schulman, F. Wolski, P. Dhariwal, A. Radford, O. Klimov" title="Proximal Policy Optimization Algorithms"
                     href="https://arxiv.org/abs/1707.06347" venue="2017"/>
                <Ref authors="R. A. Bradley, M. E. Terry" title="Rank Analysis of Incomplete Block Designs: I. The Method of Paired Comparisons"
                     href="https://doi.org/10.1093/biomet/39.3-4.324" venue="Biometrika, 1952"/>
            </ul>
        </>
    )
}

export default RlhfPage
