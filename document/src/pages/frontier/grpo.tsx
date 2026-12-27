import {T, useTr} from "../../libs/i18n";
import {BlockMath, InlineMath} from "../../components/math/Tex";
import Terms from "../../components/math/Terms";
import Proof from "../../components/Proof";
import Pseudocode from "../../components/Pseudocode";
import Source from "../../components/Source";
import TrainingLab from "../../components/lab/TrainingLab";
import {AdditionScene} from "../../components/lab/scenes_frontier";
import Ref from "./Ref";
import python from "../../../../python/rl/frontier/grpo.py?raw";
import typescript from "../../libs/rl/algorithms/frontier/grpo.ts?raw";

const PSEUDOCODE = `pi_ref = pretrained model;  pi = copy of pi_ref
repeat:
    draw a batch of questions
    for each question: sample G answers from pi, r_i = verify(question, y_i)     # 1
    A_i = (r_i - mean(r)) / (std(r) + eps)      within the group of G            # 2
    every token of y_i gets the advantage A_i                                    # 3
    for a few epochs:
        rho = pi(token) / pi_old(token)
        J = min(rho * A, clip(rho, 1 - e, 1 + e) * A) - beta * KL(pi, pi_ref)    # 4
        Adam step on the mean of J over tokens, answers, and questions           # 5`

const ADV = "\\hat A_i = \\frac{r_i - \\bar r}{\\operatorname{std}(r_1, \\ldots, r_G)}, \\qquad \\bar r = \\frac1G \\sum_{j=1}^{G} r_j"
const OBJ = "\\begin{gathered} J(\\theta) = \\mathbb{E}\\Big[\\frac1G \\sum_{i=1}^{G} \\frac{1}{|y_i|} \\sum_{t=1}^{|y_i|} \\big( c_{i,t} - \\beta\\, k_{i,t} \\big)\\Big] \\\\[4pt] c_{i,t} = \\min\\big(\\rho_{i,t} \\hat A_i,\\; \\operatorname{clip}(\\rho_{i,t}, 1 - \\epsilon, 1 + \\epsilon)\\, \\hat A_i\\big) \\\\[4pt] \\rho_{i,t} = \\frac{\\pi_\\theta(y_{i,t} \\mid x, y_{i,<t})}{\\pi_{\\mathrm{old}}(y_{i,t} \\mid x, y_{i,<t})} \\end{gathered}"
const KL = "k_{i,t} = \\frac{\\pi_{\\mathrm{ref}}(y_{i,t} \\mid \\cdot)}{\\pi_\\theta(y_{i,t} \\mid \\cdot)} - \\log \\frac{\\pi_{\\mathrm{ref}}(y_{i,t} \\mid \\cdot)}{\\pi_\\theta(y_{i,t} \\mid \\cdot)} - 1 \\;\\ge\\; 0"
const LOO = "r_i - \\bar r = \\frac{G - 1}{G}\\,\\big(r_i - \\bar r_{-i}\\big), \\qquad \\bar r_{-i} = \\frac{1}{G - 1}\\sum_{j \\ne i} r_j"
const ZERO = "\\mathbb{E}\\big[\\bar r_{-i}\\, \\nabla_\\theta \\log \\pi_\\theta(y_i)\\big] = \\mathbb{E}[\\bar r_{-i}]\\; \\sum_y \\nabla_\\theta \\pi_\\theta(y) = \\mathbb{E}[\\bar r_{-i}]\\; \\nabla_\\theta 1 = 0"
const RESULT = "\\mathbb{E}\\Big[\\frac1G \\sum_{i=1}^{G} (r_i - \\bar r)\\, \\nabla_\\theta \\log \\pi_\\theta(y_i)\\Big] = \\frac{G - 1}{G}\\; \\nabla_\\theta\\, \\mathbb{E}_{y \\sim \\pi_\\theta}[r(y)]"

const GrpoPage = () => {
    const t = useTr()
    return (
        <>
            <T
                en={<p>
                    For a mathematics problem or a programming task, a program can check the answer. No human preference has to be
                    modelled. Group Relative Policy Optimization (Shao et al., 2024) is a variant of PPO that makes this kind of
                    training cheaper. It samples several answers per question and uses their average as the baseline, so the
                    value network disappears. DeepSeek-R1 was trained with it.
                </p>}
                ko={<p>
                    수학 문제나 프로그래밍 과제는 프로그램으로 답을 검사할 수 있다. 사람의 preference를 모델로 만들 필요가 없다. Group Relative Policy
                    Optimization(Shao et al., 2024)은 PPO를 변형해 이런 학습의 비용을 줄인 방법이다. 문제마다 답을 여러 개 뽑고 그 평균을
                    baseline으로 쓰기 때문에 value network가 없어진다. DeepSeek-R1이 이 방법으로 학습됐다.
                </p>}
            />

            <h2>{t("Rewards from a Verifier", "Verifier가 주는 보상")}</h2>
            <T
                en={<>
                    <p>
                        The reward is 1 if the final answer matches or the unit tests pass, and 0 otherwise. Reinforcement learning with
                        such rewards is called RLVR, for <em>verifiable rewards</em> (Lambert et al., 2024). Unlike a learned reward model,
                        the verifier does not get worse when the policy moves away from the starting model, so training can continue much
                        longer. It can still be exploited: a program may pass weak tests, and a correct final number may follow from a wrong
                        argument.
                    </p>
                    <p>
                        The signal is sparse. If the starting model never solves a problem, all its answers get 0 and nothing can
                        be learned from it. RLVR makes more frequent what the model can already do sometimes. The pretrained model
                        therefore matters a great deal, and problems are chosen to be neither too easy nor too hard.
                    </p>
                </>}
                ko={<>
                    <p>
                        최종 답이 일치하거나 unit test를 통과하면 보상이 1이고, 아니면 0이다. 이런 보상(<em>verifiable reward</em>)을 쓰는 강화학습을
                        RLVR이라고 한다(Lambert et al., 2024). 학습된 reward model과 달리 verifier는 정책이 출발 모델과 멀어져도 나빠지지 않는다. 그래서
                        훨씬 오래 학습할 수 있다. 빈틈은 여전히 있다. 허술하게 짠 테스트를 통과하는 프로그램도 있고, 틀린 풀이로 맞는 숫자가 나오기도 한다.
                    </p>
                    <p>
                        보상은 sparse하다. 출발 모델이 한 번도 풀지 못하는 문제에서는 모든 답이 0점이라 배울 것이 없다. RLVR은 모델이 가끔이라도 해내는 일을
                        더 자주 하게 만든다. 그래서 pretrained model의 실력이 중요하고, 문제도 너무 쉽거나 아예 풀 수 없는 것은 피해서 고른다.
                    </p>
                </>}
            />

            <h2>{t("The Group-Relative Advantage", "Group-relative advantage")}</h2>
            <T
                en={<>
                    <p>
                        PPO needs to know whether an answer was better than expected. Its critic predicts the expected reward, and for a
                        language model the critic is another large network. But a language model can be asked the same question
                        many times, and the average reward of those attempts estimates the same quantity:
                    </p>
                    <BlockMath math={ADV}/>
                    <Terms items={[
                        ["G", <><strong>new term</strong>: group size, the number of answers sampled for one question</>],
                        ["r_i", "reward of answer i"],
                        ["\\bar r", "average reward of the group, the baseline"],
                        ["\\operatorname{std}", "standard deviation within the group"],
                        ["\\hat A_i", <><strong>new term</strong>: group-relative advantage, the same for all tokens of answer i</>],
                    ]}/>
                    <p>
                        The rest is the clipped objective of PPO with a KL penalty that is computed directly and not mixed into the
                        reward:
                    </p>
                    <BlockMath math={OBJ}/>
                    <Terms items={[
                        ["x, y_i", "question, and the i-th of G sampled answers"],
                        ["|y_i|, y_{i,t}, y_{i,<t}", "number of tokens of answer i, its token t, and the tokens before it"],
                        ["\\pi_\\theta, \\pi_{\\mathrm{old}}", "policy being updated, and policy that sampled the answers"],
                        ["\\rho_{i,t}", "probability ratio of the token under the two"],
                        ["c_{i,t}, \\epsilon", "clipped gain of the token, and clip range"],
                        ["\\hat A_i", "group-relative advantage"],
                        ["\\beta, k_{i,t}", "weight of the KL penalty, and its estimate for one token (next formula)"],
                        ["\\mathbb{E}", "average over questions"],
                    ]}/>
                    <BlockMath math={KL}/>
                    <Terms items={[
                        ["k_{i,t}", "contribution of the token to KL(π_θ ‖ π_ref). It is never negative, which keeps the variance low"],
                        ["\\pi_{\\mathrm{ref}}", "model before reinforcement learning"],
                        ["\\pi_\\theta", "policy being updated"],
                        ["y_{i,t}", "token t of answer i. The dot stands for the question and the earlier tokens"],
                    ]}/>
                    <p>
                        Without the clip, the KL penalty, and the division by the standard deviation, this is REINFORCE with a baseline
                        that is estimated from samples. Ahmadian et al. (2024) had argued for that simple form (RLOO). In language
                        models GAE has little to add: there is one reward at the end, transitions are deterministic, and restarting from
                        the same question costs nothing.
                    </p>
                    <p>
                        A group in which all answers are right, or all are wrong, has <InlineMath math="r_i = \bar r"/> and
                        contributes nothing. The share of groups with both right and wrong answers is highest for questions of medium difficulty and
                        grows with <InlineMath math="G"/>.
                    </p>
                </>}
                ko={<>
                    <p>
                        PPO는 어떤 답이 기대보다 좋았는지 알아야 한다. 기대되는 보상을 critic이 예측하는데, 언어 모델에서는 critic도 거대한 신경망이다.
                        그런데 언어 모델에는 같은 질문을 몇 번이고 다시 할 수 있다. 그 시도들의 평균 보상은 critic이 예측하려던 바로 그 값의 추정이 된다.
                    </p>
                    <BlockMath math={ADV}/>
                    <Terms items={[
                        ["G", <><strong>새로 추가된 항</strong>. group size. 한 문제에 대해 뽑는 답의 수다</>],
                        ["r_i", "답 i의 보상"],
                        ["\\bar r", "group의 평균 보상. Baseline으로 쓴다"],
                        ["\\operatorname{std}", "group 안의 표준편차"],
                        ["\\hat A_i", <><strong>새로 추가된 항</strong>. group-relative advantage. 답 i의 모든 token에 같은 값을 쓴다</>],
                    ]}/>
                    <p>
                        나머지는 PPO의 clipped objective다. KL penalty는 보상에 섞지 않고 직접 계산한다.
                    </p>
                    <BlockMath math={OBJ}/>
                    <Terms items={[
                        ["x, y_i", "문제와, 뽑은 답 G개 중 i번째"],
                        ["|y_i|, y_{i,t}, y_{i,<t}", "답 i의 token 수, 그 답의 token t, 그 앞의 token들"],
                        ["\\pi_\\theta, \\pi_{\\mathrm{old}}", "갱신 중인 정책과 답을 뽑은 정책"],
                        ["\\rho_{i,t}", "두 정책에서 그 token의 probability ratio"],
                        ["c_{i,t}, \\epsilon", "token의 clipped surrogate 항과 clip 범위"],
                        ["\\hat A_i", "group-relative advantage"],
                        ["\\beta, k_{i,t}", "KL penalty의 가중치와 token 하나에 대한 추정값(다음 식)"],
                        ["\\mathbb{E}", "문제에 대한 평균"],
                    ]}/>
                    <BlockMath math={KL}/>
                    <Terms items={[
                        ["k_{i,t}", "KL(π_θ ‖ π_ref)에 그 token이 기여하는 양. 음수가 되지 않아 분산이 작다"],
                        ["\\pi_{\\mathrm{ref}}", "강화학습을 하기 전의 모델"],
                        ["\\pi_\\theta", "갱신 중인 정책"],
                        ["y_{i,t}", "답 i의 token t. 점은 문제와 그 앞의 token들을 뜻한다"],
                    ]}/>
                    <p>
                        Clip과 KL penalty, 표준편차로 나누는 것을 빼면 sample로 baseline을 추정하는 REINFORCE가 된다. Ahmadian et al.(2024)이 이
                        단순한 형태(RLOO)로 충분하다고 주장한 바 있다. 언어 모델에서는 GAE의 이점이 작다. 보상은 끝에 한 번 나오고, transition은
                        deterministic하며, 같은 문제에서 다시 시작하는 데 드는 비용이 없다.
                    </p>
                    <p>
                        답이 모두 맞거나 모두 틀린 group에서는 <InlineMath math="r_i = \bar r"/>이므로 배우는 것이 없다. 맞은 답과 틀린 답이 섞인 group의 비율은
                        난도가 중간인 문제에서 가장 높고, <InlineMath math="G"/>가 클수록 높아진다.
                    </p>
                </>}
            />

            <h2>{t("DeepSeek-R1 and Later Work", "DeepSeek-R1과 이후 연구")}</h2>
            <T
                en={<>
                    <p>
                        DeepSeek-R1-Zero applied GRPO to a pretrained base model without any supervised fine-tuning first, with rewards
                        based on the correctness of the final answer. The model began to reflect on its own steps and to verify them. The
                        authors avoided neural reward models for this training because they had seen them being exploited. The
                        work appeared in Nature in 2025. Later papers examine the individual parts of the objective:
                    </p>
                    <ul>
                        <li><strong>DAPO</strong> (Yu et al., 2025) raises only the upper clip limit so that unlikely tokens can grow,
                            replaces groups in which all answers are right or all are wrong, averages over tokens instead of answers, and drops the KL penalty. It
                            reached 50% on AIME 2024 with a 32B model.</li>
                        <li><strong>Dr. GRPO</strong> (Liu et al., 2025) argues that dividing by the answer length favours long wrong
                            answers and that dividing by the standard deviation gives very easy and very hard questions too much weight. It
                            removes both.</li>
                        <li><strong>GSPO</strong> (Zheng et al., 2025) forms the probability ratio for the whole answer, because the
                            reward judges the whole answer and ratios of single tokens are noisy.</li>
                        <li><strong>What does RL add?</strong> Yue et al. (2025) gave the base model and its RL-trained version many
                            attempts per problem. With enough attempts the base model solved at least as many problems, so RL had mainly
                            made existing solutions more frequent. Mroueh (2026) analyses the dynamics of GRPO and gives conditions under
                            which its fixed point has a higher success rate than the reference.</li>
                        <li><strong>Diversity.</strong> How to preserve entropy during training is an active topic in 2026
                            (Petrenko et al.; Hou et al.).</li>
                        <li><strong>Baselines.</strong> A preprint from December 2026 (Weers et al.) replaces the group mean by a baseline
                            that depends on the prefix written so far, so that tokens of one answer get different advantages.</li>
                    </ul>
                </>}
                ko={<>
                    <p>
                        DeepSeek-R1-Zero는 supervised fine-tuning을 거치지 않은 pretrained model에 바로 GRPO를 적용했고, 보상은 최종 답이 맞는지로
                        정했다. 학습이 진행되면서 모델이 자기 풀이를 되돌아보고 확인하기 시작했다. 저자들은 신경망 reward model이 악용되는 것을 보고 이
                        학습에는 쓰지 않았다. 이 연구는 2025년 Nature에 실렸다. 이후의 논문들은 objective의 각 부분을 따져 본다.
                    </p>
                    <ul>
                        <li><strong>DAPO</strong>(Yu et al., 2025)는 확률이 낮은 token도 커질 수 있게 clip의 위쪽 한계만 높인다. 답이 모두 맞거나 모두 틀린 group은
                            다른 문제로 바꾸고, 답이 아니라 token에 대해 평균을 내고, KL penalty를 없앤다. 32B 모델로 AIME 2024에서 50%를 기록했다.</li>
                        <li><strong>Dr. GRPO</strong>(Liu et al., 2025)에 따르면 답의 길이로 나눌 때는 길게 틀린 답이 유리해지고, 표준편차로 나눌
                            때는 아주 쉽거나 아주 어려운 문제의 비중이 지나치게 커진다. 그래서 둘 다 뺐다.</li>
                        <li><strong>GSPO</strong>(Zheng et al., 2025)는 답 전체의 확률 비를 쓴다. 보상은 답 전체에 매기는데 token 하나하나의 비는 noise가
                            크기 때문이다.</li>
                        <li><strong>RL이 더해 주는 것은 무엇인가.</strong> Yue et al.(2025)은 base model과 RL로 학습한 모델에 문제마다 기회를 여러 번
                            주었다. 기회가 충분하면 base model이 푼 문제가 더 적지 않았다. RL은 주로 이미 있던 풀이를 더 자주 내게 한 셈이다.
                            Mroueh(2026)는 GRPO의 dynamics를 분석해, fixed point의 성공률이 reference보다 높아지는 조건을 제시했다.</li>
                        <li><strong>다양성.</strong> 학습하는 동안 entropy를 유지하는 방법을 2026년에도 활발히 연구하고 있다(Petrenko et al., Hou et
                            al.).</li>
                        <li><strong>baseline.</strong> 2026년 12월에 나온 preprint(Weers et al.)는 group 평균 대신 지금까지 쓴 앞부분에 따라 달라지는
                            baseline을 쓴다. 같은 답 안에서도 token마다 advantage가 달라진다.</li>
                    </ul>
                </>}
            />

            <h2>{t("Properties and Complexity", "성질과 복잡도")}</h2>
            <T
                en={<ul>
                    <li><strong>Memory</strong>: no critic. The reference is needed only if <InlineMath math="\beta > 0"/>.</li>
                    <li><strong>Time</strong>: generating <InlineMath math="G"/> answers per question dominates. DeepSeekMath used{" "}
                        <InlineMath math="G = 64"/>.</li>
                    <li><strong>The group mean is a valid baseline.</strong> It scales the expected gradient by{" "}
                        <InlineMath math="(G-1)/G"/> and does not change its direction (proof below).</li>
                    <li><strong>Dividing by the standard deviation is not neutral.</strong> The factor differs between questions, so the
                        sum over questions no longer follows the gradient of the average success rate.</li>
                    <li><strong>Coarse credit.</strong> All tokens of an answer share one advantage. A correct step inside a wrong
                        solution is punished with the rest.</li>
                    <li><strong>On-policy</strong>: old answers cannot be reused beyond a few epochs.</li>
                </ul>}
                ko={<ul>
                    <li><strong>메모리</strong>: critic이 없다. Reference는 <InlineMath math="\beta > 0"/>일 때만 필요하다.</li>
                    <li><strong>시간</strong>: 문제마다 답을 <InlineMath math="G"/>개 생성하는 데 대부분이 든다. DeepSeekMath는{" "}
                        <InlineMath math="G = 64"/>를 썼다.</li>
                    <li><strong>Group 평균은 올바른 baseline이다.</strong> 기울기의 기댓값에 <InlineMath math="(G-1)/G"/>가 곱해질 뿐 방향은 바뀌지
                        않는다(아래 증명).</li>
                    <li><strong>표준편차로 나누면 결과가 달라진다.</strong> 나누는 값이 문제마다 다르므로, 문제들에 대해 더한 갱신은 평균 성공률의 기울기와
                        일치하지 않는다.</li>
                    <li><strong>Credit assignment가 거칠다.</strong> 답 하나의 모든 token이 advantage를 똑같이 받는다. 틀린 풀이 안에 있는 옳은 단계도
                        함께 벌을 받는다.</li>
                    <li><strong>On-policy</strong> 방법이다. 예전에 뽑은 답은 몇 epoch만 쓰고 버려야 한다.</li>
                </ul>}
            />

            <h2>{t("The Algorithm", "알고리즘")}</h2>
            <T
                en={<p>Compared with PPO for RLHF, the critic, GAE, and the reward model are not needed. Sampling happens in groups.</p>}
                ko={<p>RLHF의 PPO와 비교하면 critic, GAE, reward model이 없다. 대신 답을 group으로 뽑는다.</p>}
            />
            <Pseudocode code={PSEUDOCODE}/>
            <T
                en={<ol>
                    <li>Sample with the current policy at temperature 1. Greedy decoding gives identical answers and no signal.</li>
                    <li>Compute mean and standard deviation inside one group. If all rewards are equal the numerator is zero, and the
                        small constant prevents a division by zero.</li>
                    <li>One number per answer is copied to all its tokens, the end token included. If the end token is left out, the
                        policy never learns when to stop.</li>
                    <li><InlineMath math="\pi_{\mathrm{old}}"/> is the policy that sampled this batch, and{" "}
                        <InlineMath math="\pi_{\mathrm{ref}}"/> is the model before RL. Confusing the two is a common mistake.</li>
                    <li>We average over tokens within an answer first, as in the original paper. DAPO and Dr. GRPO change this
                        step.</li>
                </ol>}
                ko={<ol>
                    <li>지금의 정책으로 temperature 1에서 뽑는다. Greedy로 뽑으면 답이 모두 같아서 배울 것이 없다.</li>
                    <li>평균과 표준편차는 한 group 안에서 구한다. 보상이 모두 같으면 분자가 0이고, 작은 상수를 더해 0으로 나누는 일을 막는다.</li>
                    <li>답마다 나온 숫자 하나를 EOS token까지 모든 token에 똑같이 준다. EOS token을 빼면 언제 멈출지 배우지 못한다.</li>
                    <li><InlineMath math="\pi_{\mathrm{old}}"/>는 이번 batch를 뽑은 정책이고 <InlineMath math="\pi_{\mathrm{ref}}"/>는 RL을 하기
                        전의 모델이다. 둘을 혼동하는 실수가 흔하다.</li>
                    <li>원 논문처럼 먼저 답 안에서 token에 대해 평균을 낸다. DAPO와 Dr. GRPO는 이 부분을 바꿨다.</li>
                </ol>}
            />

            <Proof title={t("The group mean leaves the direction of the gradient unchanged", "Group 평균을 빼도 기울기의 방향은 바뀌지 않는다")}>
                <T
                    en={<>
                        <p>
                            Fix one question. Assume <InlineMath math="G \ge 2"/> answers drawn independently from{" "}
                            <InlineMath math="\pi_\theta"/>, a reward <InlineMath math="r(y)"/> that depends only on the answer, and no
                            division by the standard deviation.
                        </p>
                        <p><strong>Step 1.</strong> Split the mean into answer <InlineMath math="i"/> and the others:</p>
                        <BlockMath math={LOO}/>
                        <Terms items={[
                            ["r_i, r_j", "rewards of answers i and j"],
                            ["\\bar r", "mean over all G rewards"],
                            ["\\bar r_{-i}", "mean over the other G − 1 rewards"],
                            ["G", "group size"],
                        ]}/>
                        <p>
                            <strong>Step 2.</strong> The other rewards are independent of <InlineMath math="y_i"/>, so the expectation of
                            the product factorizes:
                        </p>
                        <BlockMath math={ZERO}/>
                        <Terms items={[
                            ["\\bar r_{-i}", "mean reward of the other answers"],
                            ["y_i, y", "answer i, and any possible answer"],
                            ["\\pi_\\theta", "policy, whose probabilities sum to 1"],
                            ["\\nabla_\\theta", "gradient with respect to the parameters"],
                        ]}/>
                        <p>
                            <strong>Step 3.</strong> Combine both, and use the policy gradient identity{" "}
                            <InlineMath math="\mathbb{E}[r_i \nabla_\theta \log \pi_\theta(y_i)] = \nabla_\theta \mathbb{E}[r]"/>:
                        </p>
                        <BlockMath math={RESULT}/>
                        <Terms items={[
                            ["r_i, \\bar r, G", "reward of answer i, group mean, group size"],
                            ["\\nabla_\\theta \\log \\pi_\\theta(y_i)", "gradient of the log-probability of answer i"],
                            ["\\mathbb{E}_{y \\sim \\pi_\\theta}[r(y)]", "success rate on this question"],
                        ]}/>
                        <p>
                            <strong>Conclusion.</strong> The factor <InlineMath math="(G-1)/G"/> is the same for all questions and is
                            absorbed by the step size. This covers the first gradient step of an iteration. With clipping, several epochs,
                            or the division by the standard deviation, the update is no longer an unbiased policy gradient.{" "}
                            <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                    ko={<>
                        <p>
                            문제 하나를 고정한다. 답 <InlineMath math="G \ge 2"/>개를 <InlineMath math="\pi_\theta"/>에서 독립으로 뽑고, 보상{" "}
                            <InlineMath math="r(y)"/>는 답에만 의존하며, 표준편차로 나누지 않는다고 가정한다.
                        </p>
                        <p><strong>1단계.</strong> 평균을 답 <InlineMath math="i"/>와 나머지로 나눈다.</p>
                        <BlockMath math={LOO}/>
                        <Terms items={[
                            ["r_i, r_j", "답 i와 답 j의 보상"],
                            ["\\bar r", "보상 G개 전체의 평균"],
                            ["\\bar r_{-i}", "나머지 G − 1개의 평균"],
                            ["G", "group size"],
                        ]}/>
                        <p>
                            <strong>2단계.</strong> 나머지 보상은 <InlineMath math="y_i"/>와 독립이므로 곱의 기댓값이 나뉜다.
                        </p>
                        <BlockMath math={ZERO}/>
                        <Terms items={[
                            ["\\bar r_{-i}", "나머지 답들의 평균 보상"],
                            ["y_i, y", "답 i와, 가능한 임의의 답"],
                            ["\\pi_\\theta", "정책. 확률의 합은 1이다"],
                            ["\\nabla_\\theta", "파라미터에 대한 기울기"],
                        ]}/>
                        <p>
                            <strong>3단계.</strong> 둘을 합치고 policy gradient 식{" "}
                            <InlineMath math="\mathbb{E}[r_i \nabla_\theta \log \pi_\theta(y_i)] = \nabla_\theta \mathbb{E}[r]"/>를 쓴다.
                        </p>
                        <BlockMath math={RESULT}/>
                        <Terms items={[
                            ["r_i, \\bar r, G", "답 i의 보상, group 평균, group size"],
                            ["\\nabla_\\theta \\log \\pi_\\theta(y_i)", "답 i의 log 확률의 기울기"],
                            ["\\mathbb{E}_{y \\sim \\pi_\\theta}[r(y)]", "이 문제의 성공률"],
                        ]}/>
                        <p>
                            <strong>결론.</strong> <InlineMath math="(G-1)/G"/>는 모든 문제에서 같으므로 step size에 흡수된다. 이 결과는 한 반복의 첫
                            기울기 스텝에 대한 것이다. Clip을 쓰거나, 여러 epoch을 돌거나, 표준편차로 나누면 갱신은 더 이상 편향 없는 policy
                            gradient가 아니다. <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                />
            </Proof>

            <h2>Demo</h2>
            <T
                en={<>
                    <p>
                        A small model was pretrained on one-digit additions with mostly wrong answers. It has the format right and
                        gives the correct sum about a quarter of the time. GRPO improves it with a verifier that says only right or wrong.
                        Each square is one question, and the color shows the exact probability of the correct answer. Dashed squares are
                        20 questions that GRPO never asks. In six seeds the success rate on the training questions rose to between 82% and
                        96%.
                    </p>
                    <p>
                        The held-out questions do not improve and end between 17% and 28%. The model memorizes answers and does not
                        discover addition from 80 examples. A large model may behave differently. Held-out problems have to be evaluated in either case.
                    </p>
                    <ul>
                        <li><code>group</code> = 2: fewer groups contain both right and wrong answers, and the seeds ended between 64% and
                            78%. With 32 answers per question four seeds ended between 94% and 98%, at four times the sampling cost of the
                            default.</li>
                        <li><code>baseline</code> = <code>none</code> or <code>batch</code>: about as good as the group mean here. The task is too simple to distinguish the baselines.</li>
                        <li><code>beta</code> = 1: the KL penalty holds the policy near the poor base model, and it ends near 50%.</li>
                    </ul>
                </>}
                ko={<>
                    <p>
                        작은 모델을 한 자리 덧셈으로 pretraining하되 답을 대부분 틀리게 주었다. 형식은 맞게 쓰지만 정답을 낼 확률은 4분의 1쯤이다. GRPO는
                        맞고 틀림만 알려 주는 verifier로 이 모델을 개선한다. 칸 하나가 문제 하나이고, 색은 정답을 낼 확률을 정확히 계산한 값이다. 점선 칸은
                        GRPO가 한 번도 묻지 않는 문제 20개다. Seed 여섯 개에서 학습 문제의 정답률이 82~96%로 올랐다.
                    </p>
                    <p>
                        Held-out 문제의 정답률은 오르지 않고 17~28%로 끝난다. 모델은 답을 외울 뿐, 예제 80개로 덧셈의 규칙을 발견하지는 못한다. 큰 모델은
                        다를 수 있다. 어느 경우든 학습에 쓰지 않은 문제로 평가해야 한다.
                    </p>
                    <ul>
                        <li><code>group</code>을 2로 두면 맞은 답과 틀린 답이 함께 있는 group이 줄어들고, 정답률은 64~78%로 끝났다. 32로 두면 네
                            seed가 94~98%로 끝났다. Sample은 기본값의 네 배가 든다.</li>
                        <li><code>baseline</code>을 <code>none</code>이나 <code>batch</code>로 바꿔도 여기서는 group 평균과 비슷하다. 과제가 쉬워서
                            baseline의 차이가 드러나지 않는다.</li>
                        <li><code>beta</code>를 1로 두면 KL penalty가 정책을 성능이 낮은 출발 모델 근처에 머물게 하여 50% 부근에서 끝난다.</li>
                    </ul>
                </>}
            />
            <TrainingLab
                slug="grpo" fps={20}
                label={t("Learning one-digit addition from a verifier", "Verifier로 배우는 한 자리 덧셈")}
                xLabel={{en: "GRPO iterations", ko: "GRPO 반복"}}
                controls={[
                    {name: "group", values: [2, 8, 32]},
                    {name: "baseline", values: ["group", "batch", "none"]},
                    {name: "beta", values: [0.04, 1]},
                ]}
                charts={[
                    {
                        title: {en: "Probability of the right answer", ko: "정답을 낼 확률"}, yRange: [0, 1],
                        series: [
                            {metric: "train", label: {en: "training questions", ko: "학습 문제"}},
                            {metric: "held_out", label: {en: "held-out questions", ko: "held-out 문제"}},
                        ],
                    },
                    {
                        title: {en: "Share of groups with both right and wrong answers", ko: "맞은 답과 틀린 답이 섞인 group의 비율"},
                        yRange: [0, 1], smooth: 10,
                        series: [{metric: "mixed_groups", label: {en: "share", ko: "비율"}}],
                    },
                ]}
                scene={({frame}) => (
                    <AdditionScene rate={frame.arrays.rate} heldOut={frame.arrays.held_out} questions={frame.arrays.questions}
                                   strings={frame.arrays.strings} rewards={frame.arrays.rewards}/>
                )}
            />

            <h2>Implementation</h2>
            <T
                en={<p>
                    The answers are normally one or two digits and an end token, with no chain of reasoning before them. The success rates
                    in the chart are computed exactly from the probabilities of the model.
                </p>}
                ko={<p>
                    답은 보통 한두 자리 숫자와 EOS token이고, 그 앞에 reasoning 과정이 없다. 그래프의 정답률은 모델의 확률로 정확히 계산한 값이다.
                </p>}
            />
            <Source section="frontier" slug="grpo" python={python} typescript={typescript}/>

            <h2>References</h2>
            <ul>
                <Ref authors="Z. Shao et al." title="DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models"
                     href="https://arxiv.org/abs/2402.03300" venue="2024"/>
                <Ref authors="DeepSeek-AI" title="DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning"
                     href="https://arxiv.org/abs/2501.12948" venue="Nature 645, 2025"/>
                <Ref authors="A. Ahmadian et al." title="Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs"
                     href="https://arxiv.org/abs/2402.14740" venue="2024"/>
                <Ref authors="N. Lambert et al." title="Tulu 3: Pushing Frontiers in Open Language Model Post-Training"
                     href="https://arxiv.org/abs/2411.15124" venue="2024"/>
                <Ref authors="Q. Yu et al." title="DAPO: An Open-Source LLM Reinforcement Learning System at Scale"
                     href="https://arxiv.org/abs/2503.14476" venue="2025"/>
                <Ref authors="Z. Liu et al." title="Understanding R1-Zero-Like Training: A Critical Perspective"
                     href="https://arxiv.org/abs/2503.20783" venue="2025"/>
                <Ref authors="Y. Yue et al." title="Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?"
                     href="https://arxiv.org/abs/2504.13837" venue="NeurIPS 2025"/>
                <Ref authors="C. Zheng et al." title="Group Sequence Policy Optimization"
                     href="https://arxiv.org/abs/2507.18071" venue="2025"/>
                <Ref authors="Y. Mroueh" title="RLVR: GRPO's Loss, Dynamics, and Success Amplification"
                     href="https://proceedings.mlr.press/v306/mroueh26a.html" venue="ICML 2026"/>
                <Ref authors="A. Petrenko et al." title="Entropy-Preserving Reinforcement Learning"
                     href="https://arxiv.org/abs/2603.11682" venue="ICLR 2026"/>
                <Ref authors="Y. Hou et al." title="Diversity-Preserving RLVR via Information Projection"
                     href="https://arxiv.org/abs/2612.38168" venue="2026, accepted at ICLR 2027"/>
                <Ref authors="A. Weers, D. Rueckert, M. J. Menten" title="CIPS: Correct-Incorrect Prefix Score as a Baseline for RL with Verifiable Rewards"
                     href="https://arxiv.org/abs/2612.36549" venue="2026"/>
            </ul>
        </>
    )
}

export default GrpoPage
