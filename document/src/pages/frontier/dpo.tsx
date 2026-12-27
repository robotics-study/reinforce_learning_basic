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
import python from "../../../../python/rl/frontier/dpo.py?raw";
import typescript from "../../libs/rl/algorithms/frontier/dpo.ts?raw";

const PSEUDOCODE = `pi_ref = supervised model, frozen;  pi = copy of pi_ref
pairs  = (x, y_w, y_l), y_w preferred to y_l
repeat:
    draw a minibatch of pairs
    logp(y) = sum over the tokens of y of log pi(token | x, earlier tokens)      # 1
    g_w = logp(y_w) - logp_ref(y_w);   g_l = logp(y_l) - logp_ref(y_l)           # 2
    loss = mean of -log sigmoid(beta * (g_w - g_l))                              # 3
    Adam step on pi
    log g_w and g_l separately, and judge fresh samples now and then             # 4`

const OPT = "\\pi^*(y \\mid x) = \\frac{1}{Z(x)}\\, \\pi_{\\mathrm{ref}}(y \\mid x)\\, e^{r(x, y)/\\beta}"
const INV = "r(x, y) = \\beta \\log \\frac{\\pi^*(y \\mid x)}{\\pi_{\\mathrm{ref}}(y \\mid x)} + \\beta \\log Z(x)"
const DIFF = "r(x, y_w) - r(x, y_l) = \\beta \\log \\frac{\\pi^*(y_w \\mid x)}{\\pi_{\\mathrm{ref}}(y_w \\mid x)} - \\beta \\log \\frac{\\pi^*(y_l \\mid x)}{\\pi_{\\mathrm{ref}}(y_l \\mid x)}"
const LOSS = "\\begin{gathered} g_\\theta(x, y) = \\log \\frac{\\pi_\\theta(y \\mid x)}{\\pi_{\\mathrm{ref}}(y \\mid x)} \\\\[4pt] L_{\\mathrm{DPO}}(\\theta) = -\\,\\mathbb{E}_{(x,\\, y_w,\\, y_l)}\\Big[\\log \\sigma\\Big(\\beta\\,\\big(g_\\theta(x, y_w) - g_\\theta(x, y_l)\\big)\\Big)\\Big] \\end{gathered}"
const GRAD = "\\begin{gathered} -\\nabla_\\theta L_{\\mathrm{DPO}} = \\beta\\, \\mathbb{E}\\Big[ w\\, \\big(\\nabla_\\theta \\log \\pi_\\theta(y_w \\mid x) - \\nabla_\\theta \\log \\pi_\\theta(y_l \\mid x)\\big)\\Big] \\\\[4pt] w = 1 - \\sigma\\big(\\beta\\,(g_\\theta(x, y_w) - g_\\theta(x, y_l))\\big) \\end{gathered}"
const IPO = "L_{\\mathrm{IPO}} = \\mathbb{E}\\Big[\\Big(g_\\theta(x, y_w) - g_\\theta(x, y_l) - \\frac{1}{2\\tau}\\Big)^2\\Big]"
const SIMPO = "L_{\\mathrm{SimPO}} = -\\,\\mathbb{E}\\Big[\\log \\sigma\\Big(\\frac{\\beta'}{|y_w|}\\log \\pi_\\theta(y_w \\mid x) - \\frac{\\beta'}{|y_l|}\\log \\pi_\\theta(y_l \\mid x) - m\\Big)\\Big]"
const CE = "\\ell(u) = -\\,p \\log \\sigma(u) - (1 - p) \\log \\sigma(-u), \\qquad \\ell'(u) = \\sigma(u) - p"
const CONST = "\\beta\\, g(y) - r(y) = \\beta\\, g(y') - r(y') = c"

const DpoPage = () => {
    const t = useTr()
    return (
        <>
            <T
                en={<p>
                    RLHF fits a reward model to comparisons and then fits a policy to the reward model. Rafailov et al. (2023) noticed
                    that the reward can be eliminated: the optimal policy of the RLHF objective is known in closed form, and
                    solving that formula for the reward gives an expression in the policy itself. What remains is a classification
                    loss on pairs of answers. Direct Preference Optimization needs no reward model, no critic, and no sampling
                    during training.
                </p>}
                ko={<p>
                    RLHF는 비교 데이터로 reward model을 학습하고, 그 reward model로 정책을 학습한다. Rafailov et al.(2023)은 여기서 보상을 소거할 수
                    있다는 것을 보였다. RLHF objective의 optimal policy는 식으로 알려져 있고, 이 식을 보상에 대해 풀면 정책만으로 된 식이 나온다.
                    그러면 답의 쌍에 대한 분류 손실만 남는다. Direct Preference Optimization에는 reward model도 critic도 필요 없고, 학습 중에
                    문장을 생성하지도 않는다.
                </p>}
            />

            <h2>{t("Deriving the Loss", "손실 유도")}</h2>
            <T
                en={<>
                    <p>
                        Start from the optimum of the reward minus <InlineMath math="\beta"/> times the KL divergence. It is derived on
                        the RLHF page:
                    </p>
                    <BlockMath math={OPT}/>
                    <Terms items={[
                        ["x, y", "prompt and answer"],
                        ["\\pi^*", "optimal policy of the KL-regularized objective"],
                        ["\\pi_{\\mathrm{ref}}", "frozen reference model"],
                        ["r(x, y)", "reward"],
                        ["\\beta", "weight of the KL penalty"],
                        ["Z(x)", "normalizing constant, a sum over all answers"],
                    ]}/>
                    <p><strong>Step 1.</strong> Take the logarithm and solve for the reward:</p>
                    <BlockMath math={INV}/>
                    <Terms items={[
                        ["r(x, y)", "reward, now written in terms of the optimal policy"],
                        ["\\pi^*, \\pi_{\\mathrm{ref}}", "optimal policy and reference model"],
                        ["\\beta", "weight of the KL penalty"],
                        ["Z(x)", "normalizing constant. It cannot be computed, but it depends on the prompt only"],
                    ]}/>
                    <p><strong>Step 2.</strong> Comparisons involve only the difference of two rewards for the same prompt, and there the
                        intractable term cancels:</p>
                    <BlockMath math={DIFF}/>
                    <Terms items={[
                        ["y_w, y_l", "preferred and dispreferred answer to the same prompt x"],
                        ["r", "reward"],
                        ["\\pi^*, \\pi_{\\mathrm{ref}}, \\beta", "optimal policy, reference model, KL weight"],
                    ]}/>
                    <p><strong>Step 3.</strong> Put this difference into the Bradley-Terry likelihood{" "}
                        <InlineMath math="P(y_w \succ y_l) = \sigma(r(x, y_w) - r(x, y_l))"/>, replace the unknown{" "}
                        <InlineMath math="\pi^*"/> by a network <InlineMath math="\pi_\theta"/>, and maximize the likelihood of the data:</p>
                    <BlockMath math={LOSS}/>
                    <Terms items={[
                        ["\\pi_\\theta", "policy being trained"],
                        ["g_\\theta(x, y)", <><strong>new term</strong>: log-ratio to the reference. β g plays the part of the reward</>],
                        ["\\pi_{\\mathrm{ref}}", "frozen reference model"],
                        ["\\sigma", "logistic function"],
                        ["\\beta", "KL weight of the objective that is being solved implicitly"],
                        ["\\mathbb{E}", "average over the collected comparisons (x, y_w, y_l)"],
                    ]}/>
                    <p>
                        The policy itself serves as the reward model. The gradient shows what the loss does to each pair:
                    </p>
                    <BlockMath math={GRAD}/>
                    <Terms items={[
                        ["-\\nabla_\\theta L_{\\mathrm{DPO}}", "direction of the update"],
                        ["w", "weight of the pair: near 1 while the pair is ranked wrongly, near 0 once it is ranked clearly"],
                        ["\\nabla_\\theta \\log \\pi_\\theta(y \\mid x)", "direction that makes answer y more likely"],
                        ["g_\\theta, \\beta, \\sigma", "log-ratio to the reference, KL weight, logistic function"],
                        ["\\mathbb{E}", "average over the comparisons"],
                    ]}/>
                </>}
                ko={<>
                    <p>
                        보상에서 KL divergence의 <InlineMath math="\beta"/>배를 뺀 objective의 최적해에서 출발한다. 유도는 RLHF 페이지에 있다.
                    </p>
                    <BlockMath math={OPT}/>
                    <Terms items={[
                        ["x, y", "prompt와 답"],
                        ["\\pi^*", "KL-regularized objective의 optimal policy"],
                        ["\\pi_{\\mathrm{ref}}", "고정된 reference model"],
                        ["r(x, y)", "보상"],
                        ["\\beta", "KL penalty의 가중치"],
                        ["Z(x)", "normalizing constant. 모든 답에 대한 합이다"],
                    ]}/>
                    <p><strong>1단계.</strong> log를 취하고 보상에 대해 푼다.</p>
                    <BlockMath math={INV}/>
                    <Terms items={[
                        ["r(x, y)", "보상. 이제 optimal policy로 나타낸 식이다"],
                        ["\\pi^*, \\pi_{\\mathrm{ref}}", "optimal policy와 reference model"],
                        ["\\beta", "KL penalty의 가중치"],
                        ["Z(x)", "normalizing constant. 계산할 수는 없지만 prompt에만 의존한다"],
                    ]}/>
                    <p><strong>2단계.</strong> 비교에는 같은 prompt에 대한 두 보상의 차이만 들어간다. 차이를 구하면 계산할 수 없는 항이 지워진다.</p>
                    <BlockMath math={DIFF}/>
                    <Terms items={[
                        ["y_w, y_l", "같은 prompt x에 대한 preferred 답과 dispreferred 답"],
                        ["r", "보상"],
                        ["\\pi^*, \\pi_{\\mathrm{ref}}, \\beta", "optimal policy, reference model, KL 가중치"],
                    ]}/>
                    <p><strong>3단계.</strong> 이 차이를 Bradley-Terry likelihood{" "}
                        <InlineMath math="P(y_w \succ y_l) = \sigma(r(x, y_w) - r(x, y_l))"/>에 넣는다. 모르는{" "}
                        <InlineMath math="\pi^*"/> 자리에 신경망 <InlineMath math="\pi_\theta"/>를 두고 데이터의 likelihood를 최대화한다.</p>
                    <BlockMath math={LOSS}/>
                    <Terms items={[
                        ["\\pi_\\theta", "학습하는 정책"],
                        ["g_\\theta(x, y)", <><strong>새로 추가된 항</strong>. reference에 대한 log-ratio. β g가 보상의 역할을 한다</>],
                        ["\\pi_{\\mathrm{ref}}", "고정된 reference model"],
                        ["\\sigma", "logistic 함수"],
                        ["\\beta", "이 손실이 암묵적으로 풀고 있는 objective의 KL 가중치"],
                        ["\\mathbb{E}", "모은 비교 데이터 (x, y_w, y_l)에 대한 평균"],
                    ]}/>
                    <p>
                        정책이 스스로 reward model 노릇을 한다. 기울기를 보면 쌍마다 어떤 일이 일어나는지 알 수 있다.
                    </p>
                    <BlockMath math={GRAD}/>
                    <Terms items={[
                        ["-\\nabla_\\theta L_{\\mathrm{DPO}}", "갱신 방향"],
                        ["w", "쌍의 가중치. 순서를 틀리게 매기는 동안은 1에 가깝고, 확실히 맞히면 0에 가까워진다"],
                        ["\\nabla_\\theta \\log \\pi_\\theta(y \\mid x)", "답 y의 확률을 높이는 방향"],
                        ["g_\\theta, \\beta, \\sigma", "reference에 대한 log-ratio, KL 가중치, logistic 함수"],
                        ["\\mathbb{E}", "비교 데이터에 대한 평균"],
                    ]}/>
                </>}
            />

            <h2>{t("Likelihood of the Preferred Answer", "Preferred 답의 likelihood")}</h2>
            <T
                en={<>
                    <p>
                        The loss depends on the gap between the two log-ratios and not on their level. It can be reduced by lowering the
                        dispreferred answer a lot and the preferred one a little. In practice the probability of the preferred answers often
                        falls during DPO training. That probability moves to answers that are in neither column of the data.
                    </p>
                    <p>
                        This is not always a failure. If both answers of a pair are mediocre, the optimal policy itself makes them less
                        likely. It becomes one when this probability moves to bad answers. Razin et al. (2025) call it{" "}
                        <em>likelihood displacement</em> and give an example in which training Llama-3-8B-Instruct to refuse unsafe
                        requests lowered its refusal rate from 74.4% to 33.4%. Pairs of very similar answers are the main cause in their
                        analysis. Smaug (Pal et al., 2024) adds a penalty when the preferred answer loses probability.
                    </p>
                    <p>
                        A second weakness is that the data never changes. The loss says nothing about answers outside the data, and the
                        policy moves away from the reference that produced them. Rafailov et al. (2024) observed the rise and fall known
                        from reward models in DPO as well, and Xu et al. (2024) found carefully tuned PPO to be better than DPO in their
                        benchmarks. A common remedy is to sample new pairs from the current policy and repeat.
                    </p>
                </>}
                ko={<>
                    <p>
                        손실은 두 log-ratio의 차이에만 의존하고 각각의 크기와는 상관이 없다. Dispreferred 답을 많이 낮추고 preferred 답을 조금 낮춰도
                        손실은 줄어든다. 실제로 DPO로 학습하는 동안 preferred 답의 확률이 떨어지는 일이 많다. 줄어든 만큼의 확률은 데이터의 어느
                        쪽에도 없는 답으로 옮겨 간다.
                    </p>
                    <p>
                        항상 실패인 것은 아니다. 한 쌍의 두 답이 모두 그저 그렇다면 optimal policy도 둘의 확률을 낮춘다. 옮겨 간 확률이 나쁜 답에
                        쌓일 때가 문제다. Razin et al.(2025)은 이 현상을 <em>likelihood displacement</em>라고 불렀다. 이들의 예에서는 위험한 요청을
                        거절하도록 Llama-3-8B-Instruct를 학습시켰더니 74.4%이던 거절률이 33.4%로 떨어졌다. 분석에 따르면 서로 아주 비슷한 두 답을
                        짝지은 데이터가 주된 원인이다. Smaug(Pal et al., 2024)는 preferred 답의 확률이 줄면 penalty를 준다.
                    </p>
                    <p>
                        데이터가 고정되어 있다는 약점도 있다. 손실은 데이터 밖의 답에 대해 아무 말도 하지 않는데, 정책은 데이터를 만든 reference와 점점
                        멀어진다. Rafailov et al.(2024)은 reward model을 쓸 때처럼 성능이 올랐다가 떨어지는 현상을 DPO에서도 관찰했다. Xu et
                        al.(2024)의 벤치마크에서는 세심하게 조정한 PPO가 DPO보다 나았다. 지금의 정책으로 새 쌍을 만들어 되풀이하는 것이 흔한 처방이다.
                    </p>
                </>}
            />

            <h2>{t("IPO, KTO, and SimPO", "IPO, KTO, SimPO")}</h2>
            <T
                en={<>
                    <p>
                        <strong>IPO</strong> (Azar et al., 2023). If one answer of a pair is always preferred, the DPO loss decreases
                        forever as the gap grows, and the pull toward the reference is lost. IPO regresses the gap to a finite target:
                    </p>
                    <BlockMath math={IPO}/>
                    <Terms items={[
                        ["g_\\theta(x, y)", "log-ratio of the policy to the reference"],
                        ["y_w, y_l", "preferred and dispreferred answer"],
                        ["\\tau", <><strong>new term</strong>: regularization weight; the gap of a unanimous pair settles at 1/(2τ)</>],
                        ["\\mathbb{E}", "average over the comparisons"],
                    ]}/>
                    <p>
                        <strong>SimPO</strong> (Meng et al., 2024) drops the reference model. It compares the average log-probability per
                        token and asks for a margin:
                    </p>
                    <BlockMath math={SIMPO}/>
                    <Terms items={[
                        ["\\pi_\\theta", "policy being trained"],
                        ["y_w, y_l", "preferred and dispreferred answer to the prompt x"],
                        ["|y|", "number of tokens of an answer. Dividing by it removes the advantage of short answers"],
                        ["\\beta'", "scale of the implicit reward (1/β in our implementation)"],
                        ["m", <><strong>new term</strong>: margin by which the preferred answer has to win</>],
                        ["\\sigma, \\mathbb{E}", "logistic function, average over the comparisons"],
                    ]}/>
                    <p>
                        Without the reference no term measures the distance from the starting model. Only small learning rates and early
                        stopping keep the policy near it. <strong>KTO</strong> (Ethayarajh et al., 2024) does not need pairs. Each answer
                        carries a label, desirable or undesirable, which is how feedback buttons in a product deliver data. The demo
                        implements DPO, IPO, and SimPO.
                    </p>
                </>}
                ko={<>
                    <p>
                        <strong>IPO</strong>(Azar et al., 2023). 한 쌍에서 언제나 같은 답이 뽑히면, DPO 손실은 차이가 커질수록 끝없이 줄고
                        reference로 당기는 힘이 사라진다. IPO는 차이를 유한한 target에 맞춘다.
                    </p>
                    <BlockMath math={IPO}/>
                    <Terms items={[
                        ["g_\\theta(x, y)", "reference에 대한 정책의 log-ratio"],
                        ["y_w, y_l", "preferred 답과 dispreferred 답"],
                        ["\\tau", <><strong>새로 추가된 항</strong>. regularization 가중치. 판단이 만장일치인 쌍의 차이는 1/(2τ)에 머문다</>],
                        ["\\mathbb{E}", "비교 데이터에 대한 평균"],
                    ]}/>
                    <p>
                        <strong>SimPO</strong>(Meng et al., 2024)는 reference model을 쓰지 않는다. Token당 평균 log 확률을 비교하고 일정한 margin을
                        요구한다.
                    </p>
                    <BlockMath math={SIMPO}/>
                    <Terms items={[
                        ["\\pi_\\theta", "학습하는 정책"],
                        ["y_w, y_l", "prompt x에 대한 preferred 답과 dispreferred 답"],
                        ["|y|", "답의 token 수. 이것으로 나누면 짧은 답이 유리해지지 않는다"],
                        ["\\beta'", "암묵적 보상의 크기(이 구현에서는 1/β)"],
                        ["m", <><strong>새로 추가된 항</strong>. preferred 답이 이겨야 하는 margin</>],
                        ["\\sigma, \\mathbb{E}", "logistic 함수, 비교 데이터에 대한 평균"],
                    ]}/>
                    <p>
                        Reference가 없으므로 출발 모델과의 거리를 재는 항도 없다. Learning rate를 작게 잡고 일찍 멈춰야 근처에 머문다.{" "}
                        <strong>KTO</strong>(Ethayarajh et al., 2024)는 쌍이 필요 없다. 답마다 바람직한지 아닌지만 표시하면 되고, 서비스에 달린
                        좋아요 버튼에서 얻는 데이터가 이런 모양이다. 데모에는 DPO, IPO, SimPO를 구현했다.
                    </p>
                </>}
            />

            <h2>{t("Properties and Complexity", "성질과 복잡도")}</h2>
            <T
                en={<ul>
                    <li><strong>Same optimum as RLHF, under conditions.</strong> With Bradley-Terry preferences, unlimited data that
                        connects all answers, and a policy class that contains it, the minimizer is <InlineMath math="\pi^*"/> (proof
                        below). With finite data the two methods generalize differently.</li>
                    <li><strong>Offline.</strong> The set of pairs is fixed. Mistakes that the trained policy starts to make are never
                        corrected.</li>
                    <li><strong>Cost</strong>: per pair two passes through the policy and two through the reference. The reference
                        values never change and can be stored. Nothing has to be generated.</li>
                    <li><strong>Little to tune.</strong> There is no critic, no clip range, and no reward normalization.</li>
                    <li><strong>No separate reward model</strong> is available afterwards to score new answers or filter data.</li>
                </ul>}
                ko={<ul>
                    <li><strong>조건이 맞으면 RLHF와 최적해가 같다.</strong> preference가 Bradley-Terry를 따르고, 모든 답을 이어 주는 데이터가 한없이
                        많고, 신경망이 그 정책을 표현할 수 있으면 최소점은 <InlineMath math="\pi^*"/>다(아래 증명). 데이터가 유한하면 두 방법은
                        다르게 일반화한다.</li>
                    <li><strong>Offline 방법이다.</strong> 쌍의 집합이 고정되어 있다. 학습된 정책이 새로 저지르기 시작한 실수는 고쳐지지 않는다.</li>
                    <li><strong>비용</strong>: 쌍마다 정책을 두 번, reference를 두 번 계산한다. Reference 쪽 값은 바뀌지 않으므로 저장해 두면
                        된다. 문장을 생성할 필요가 없다.</li>
                    <li><strong>조정할 것이 적다.</strong> Critic도, clip 범위도, 보상 정규화도 없다.</li>
                    <li><strong>Reward model이 남지 않는다.</strong> 나중에 새 답을 평가하거나 데이터를 거를 때 쓸 것이 없다.</li>
                </ul>}
            />

            <h2>{t("The Algorithm", "알고리즘")}</h2>
            <T
                en={<p>The loop is ordinary supervised learning on pairs. Most mistakes happen in the computation of the log-probabilities.</p>}
                ko={<p>쌍에 대한 평범한 supervised learning이다. 실수는 대부분 log 확률을 계산하는 곳에서 생긴다.</p>}
            />
            <Pseudocode code={PSEUDOCODE}/>
            <T
                en={<ol>
                    <li>Sum over the tokens of the answer, the end token included and the prompt excluded. DPO uses the sum. Taking the
                        mean changes the objective.</li>
                    <li>The reference is evaluated without gradient. It should be the model that produced the answers, or at least one
                        for which they are likely.</li>
                    <li>Use a numerically stable <code>softplus</code> of the negative margin. A small <InlineMath math="\beta"/> means
                        weak regularization, which is easy to remember the wrong way round.</li>
                    <li>The loss and the ranking accuracy on the pairs keep improving during over-optimization. Watch the two log-ratios
                        and evaluate generated text.</li>
                </ol>}
                ko={<ol>
                    <li>답의 token에 대해 더한다. EOS token은 넣고 prompt는 뺀다. DPO는 합을 쓴다. 평균을 쓰면 objective가 달라진다.</li>
                    <li>Reference는 기울기 없이 계산한다. 답을 만든 바로 그 모델이거나, 적어도 그 답들이 나올 만한 모델이어야 한다.</li>
                    <li>차이의 부호를 바꿔 수치적으로 안정한 <code>softplus</code>에 넣는다. <InlineMath math="\beta"/>가 작으면 regularization이
                        약하다. 방향을 거꾸로 기억하기 쉽다.</li>
                    <li>Over-optimization이 일어나는 동안에도 손실과 쌍의 순서를 맞히는 정확도는 계속 좋아진다. 두 log-ratio를 따로 보고, 생성한
                        글을 평가해야 한다.</li>
                </ol>}
            />

            <Proof title={t("The population minimizer of the DPO loss is the RLHF optimum", "데이터가 무한할 때 DPO 손실의 최소점은 RLHF의 최적해다")}>
                <T
                    en={<>
                        <p>
                            Fix a prompt. Assume finitely many answers with <InlineMath math="\pi_{\mathrm{ref}}(y) > 0"/>, preferences
                            that follow Bradley-Terry with reward <InlineMath math="r"/>, and data in which every pair of answers is
                            compared with positive probability. The policy may be any distribution. Write{" "}
                            <InlineMath math="g(y) = \log \pi(y) - \log \pi_{\mathrm{ref}}(y)"/>.
                        </p>
                        <p><strong>Step 1.</strong> Take one pair, and let <InlineMath math="p = \sigma(r(y) - r(y'))"/> and{" "}
                            <InlineMath math="u = \beta(g(y) - g(y'))"/>. Averaged over the annotator&apos;s answer, its loss is</p>
                        <BlockMath math={CE}/>
                        <Terms items={[
                            ["\\ell(u), \\ell'(u)", "expected loss of this pair, and its derivative"],
                            ["p", "probability that the annotator prefers y"],
                            ["u", "margin assigned by the policy"],
                            ["\\sigma", "logistic function, with σ(−u) = 1 − σ(u)"],
                        ]}/>
                        <p>
                            The derivative increases in <InlineMath math="u"/>, so the unique minimum is at{" "}
                            <InlineMath math="\sigma(u) = p"/>, that is <InlineMath math="u = r(y) - r(y')"/>.
                        </p>
                        <p><strong>Step 2.</strong> The optimal policy <InlineMath math="\pi^*"/> of the RLHF objective attains this for
                            all pairs at once, by Step 2 of the derivation. A minimizer of the total loss therefore has to attain it for
                            every pair as well. Rearranged:</p>
                        <BlockMath math={CONST}/>
                        <Terms items={[
                            ["g(y)", "log-ratio of the minimizing policy to the reference"],
                            ["r(y)", "reward of answer y"],
                            ["\\beta", "KL weight"],
                            ["y, y'", "any two answers"],
                            ["c", "a constant that does not depend on the answer"],
                        ]}/>
                        <p>
                            <strong>Conclusion.</strong> <InlineMath math="\pi(y) = \pi_{\mathrm{ref}}(y)\, e^{r(y)/\beta}\, e^{c/\beta}"/>.
                            Probabilities sum to one, which forces <InlineMath math="e^{c/\beta} = 1/Z"/>, and so{" "}
                            <InlineMath math="\pi = \pi^*"/>. <InlineMath math="\blacksquare"/>
                        </p>
                        <p>
                            Real data violates the assumptions: most pairs are labelled once, and nearly all pairs are never compared.
                        </p>
                    </>}
                    ko={<>
                        <p>
                            Prompt 하나를 고정한다. 답은 유한 개이고 모두 <InlineMath math="\pi_{\mathrm{ref}}(y) > 0"/>이며, preference는 보상{" "}
                            <InlineMath math="r"/>의 Bradley-Terry 모델을 따르고, 모든 답의 쌍이 양의 확률로 비교된다고 가정한다. 정책은 어떤
                            분포든 될 수 있다. <InlineMath math="g(y) = \log \pi(y) - \log \pi_{\mathrm{ref}}(y)"/>로 쓰자.
                        </p>
                        <p><strong>1단계.</strong> 한 쌍을 잡고 <InlineMath math="p = \sigma(r(y) - r(y'))"/>,{" "}
                            <InlineMath math="u = \beta(g(y) - g(y'))"/>라 하자. 평가자의 대답에 대해 평균한 손실은 다음과 같다.</p>
                        <BlockMath math={CE}/>
                        <Terms items={[
                            ["\\ell(u), \\ell'(u)", "이 쌍의 손실의 기댓값과 그 도함수"],
                            ["p", "평가자가 y를 고를 확률"],
                            ["u", "정책이 매긴 차이"],
                            ["\\sigma", "logistic 함수. σ(−u) = 1 − σ(u)이다"],
                        ]}/>
                        <p>
                            도함수가 <InlineMath math="u"/>에 대해 증가하므로 최소점은 <InlineMath math="\sigma(u) = p"/>인 곳 하나뿐이다. 곧{" "}
                            <InlineMath math="u = r(y) - r(y')"/>이다.
                        </p>
                        <p><strong>2단계.</strong> RLHF objective의 optimal policy <InlineMath math="\pi^*"/>는 유도의 2단계 식에 따라 모든 쌍에서
                            동시에 이 값을 갖는다. 그러므로 전체 손실의 최소점도 모든 쌍에서 이 값을 가져야 한다. 정리하면 다음과 같다.</p>
                        <BlockMath math={CONST}/>
                        <Terms items={[
                            ["g(y)", "최소점에 있는 정책의 reference에 대한 log-ratio"],
                            ["r(y)", "답 y의 보상"],
                            ["\\beta", "KL 가중치"],
                            ["y, y'", "임의의 두 답"],
                            ["c", "답과 무관한 상수"],
                        ]}/>
                        <p>
                            <strong>결론.</strong>{" "}
                            <InlineMath math="\pi(y) = \pi_{\mathrm{ref}}(y)\, e^{r(y)/\beta}\, e^{c/\beta}"/>이다. 확률의 합이 1이어야 하므로{" "}
                            <InlineMath math="e^{c/\beta} = 1/Z"/>이고, 따라서 <InlineMath math="\pi = \pi^*"/>이다.{" "}
                            <InlineMath math="\blacksquare"/>
                        </p>
                        <p>
                            실제 데이터는 이 가정을 만족하지 않는다. 대부분의 쌍은 한 번만 평가되고, 거의 모든 쌍은 비교된 적이 없다.
                        </p>
                    </>}
                />
            </Proof>

            <h2>Demo</h2>
            <T
                en={<>
                    <p>
                        The toy language, the annotator, and the number of comparisons (2,000) are those of the RLHF page, with a best
                        gold score of 2.5. In eight seeds the gold score of the samples started between 0.1 and 0.7 and ended between 1.5
                        and 2.2. The right chart shows the log-ratios on the training pairs. The preferred answers became{" "}
                        <em>less</em> likely in every seed, by about 0.9 to 1.5 nats, while the dispreferred ones fell by 1.7 to 3.3. The policy
                        improved all the same, because it writes better strings than either column of the data.
                    </p>
                    <ul>
                        <li><InlineMath math="\beta = 0.1"/>: the preferred answers fall by 15 nats or more. The gold score reaches about
                            1.6 to 1.8 early and then usually declines. Five seeds ended between −2.9 and 1.8.</li>
                        <li><InlineMath math="\beta = 2"/>: the policy hardly leaves the reference, and the score stays below 1.</li>
                        <li><code>loss</code> = <code>ipo</code> with <InlineMath math="\beta = 0.1"/>: the target gap is finite, and three
                            seeds ended between 1.3 and 1.8 without the collapse that DPO shows at this value.</li>
                        <li><code>loss</code> = <code>simpo</code>: with no term that keeps it near the reference it is less stable here. Three
                            seeds ended at 1.9, 1.1, and −1.5.</li>
                    </ul>
                </>}
                ko={<>
                    <p>
                        Toy language와 평가자, 비교 데이터의 수(2,000개)는 RLHF 페이지와 같고 gold score의 최댓값은 2.5다. Seed 여덟 개에서 생성한
                        문장의 gold score가 0.1~0.7로 시작해 1.5~2.2로 끝났다. 오른쪽 그래프는 학습에 쓴 쌍의 log-ratio다. Preferred 답의 확률은 모든
                        seed에서 <em>줄었다</em>. 0.9~1.5 nat 정도다. Dispreferred 답은 1.7~3.3 nat 줄었다. 그래도 정책은 좋아졌다. 데이터의 어느 쪽
                        답보다도 나은 문장을 쓰기 때문이다.
                    </p>
                    <ul>
                        <li><InlineMath math="\beta = 0.1"/>: preferred 답이 15 nat 넘게 떨어진다. Gold score는 초반에 1.6~1.8까지 올랐다가 대개
                            내려간다. 다섯 seed가 −2.9~1.8로 끝났다.</li>
                        <li><InlineMath math="\beta = 2"/>: 정책이 reference를 거의 떠나지 않고 점수는 1을 넘지 못한다.</li>
                        <li><code>loss</code>를 <code>ipo</code>로, <InlineMath math="\beta"/>를 0.1로 두면 target이 유한하다. 세 seed가 1.3~1.8로
                            끝났고, 같은 값에서 DPO가 보인 붕괴는 없었다.</li>
                        <li><code>loss</code>를 <code>simpo</code>로 두면 reference와의 거리를 제한하는 항이 없어 여기서는 덜 안정적이다. 세 seed가 1.9, 1.1,
                            −1.5로 끝났다.</li>
                    </ul>
                </>}
            />
            <TrainingLab
                slug="dpo" fps={10}
                label={t("Fitting the policy to comparisons", "비교 데이터에 정책 맞추기")}
                xLabel={{en: "gradient updates", ko: "갱신 횟수"}}
                controls={[
                    {name: "loss", values: ["dpo", "ipo", "simpo"]},
                    {name: "beta", values: [0.1, 0.5, 2]},
                ]}
                charts={[
                    {
                        title: {en: "Gold score of sampled strings", ko: "생성한 문장의 gold score"},
                        series: [{metric: "gold", label: {en: "gold score", ko: "gold score"}}],
                        marks: [{y: 2.5, label: {en: "best gold score", ko: "최댓값"}}],
                    },
                    {
                        title: {en: "Mean log π / π_ref on the training pairs", ko: "학습 쌍의 평균 log π / π_ref"},
                        series: [
                            {metric: "preferred", label: {en: "preferred", ko: "preferred"}},
                            {metric: "dispreferred", label: {en: "dispreferred", ko: "dispreferred"}},
                        ],
                    },
                ]}
                scene={({frame}) => (
                    <StringsScene strings={frame.arrays.strings} words={WORDS} colors={WORD_COLORS}
                                  columns={[{title: "gold", values: frame.arrays.gold_scores}]}/>
                )}
            />

            <h2>Implementation</h2>
            <T
                en={<p>
                    The comparisons are sampled from the reference model itself, which is the favourable case. There is no prompt, and
                    KTO is not implemented. In the code <code>beta</code> is <InlineMath math="\tau"/> for IPO and the inverse of{" "}
                    <InlineMath math="\beta'"/> for SimPO, so that a smaller value means a larger change for all three.
                </p>}
                ko={<p>
                    비교할 답을 reference model에서 직접 뽑았으므로 DPO에 유리한 조건이다. Prompt가 없고 KTO는 구현하지 않았다. 코드의{" "}
                    <code>beta</code>는 IPO에서는 <InlineMath math="\tau"/>, SimPO에서는 <InlineMath math="\beta'"/>의 역수다. 세 손실 모두
                    값이 작을수록 정책이 많이 바뀐다.
                </p>}
            />
            <Source section="frontier" slug="dpo" python={python} typescript={typescript}/>

            <h2>References</h2>
            <ul>
                <Ref authors="R. Rafailov et al." title="Direct Preference Optimization: Your Language Model is Secretly a Reward Model"
                     href="https://arxiv.org/abs/2305.18290" venue="2023"/>
                <Ref authors="M. G. Azar et al." title="A General Theoretical Paradigm to Understand Learning from Human Preferences"
                     href="https://arxiv.org/abs/2310.12036" venue="2023"/>
                <Ref authors="K. Ethayarajh, W. Xu, N. Muennighoff, D. Jurafsky, D. Kiela" title="KTO: Model Alignment as Prospect Theoretic Optimization"
                     href="https://arxiv.org/abs/2402.01306" venue="ICML 2024"/>
                <Ref authors="Y. Meng, M. Xia, D. Chen" title="SimPO: Simple Preference Optimization with a Reference-Free Reward"
                     href="https://arxiv.org/abs/2405.14734" venue="NeurIPS 2024"/>
                <Ref authors="N. Razin et al." title="Unintentional Unalignment: Likelihood Displacement in Direct Preference Optimization"
                     href="https://arxiv.org/abs/2410.08847" venue="ICLR 2025"/>
                <Ref authors="A. Pal et al." title="Smaug: Fixing Failure Modes of Preference Optimisation with DPO-Positive"
                     href="https://arxiv.org/abs/2402.13228" venue="2024"/>
                <Ref authors="R. Rafailov et al." title="Scaling Laws for Reward Model Overoptimization in Direct Alignment Algorithms"
                     href="https://arxiv.org/abs/2406.02900" venue="NeurIPS 2024"/>
                <Ref authors="S. Xu et al." title="Is DPO Superior to PPO for LLM Alignment? A Comprehensive Study"
                     href="https://arxiv.org/abs/2404.10719" venue="ICML 2024"/>
            </ul>
        </>
    )
}

export default DpoPage
