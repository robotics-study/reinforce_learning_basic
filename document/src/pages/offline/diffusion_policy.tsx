import {T, useTr} from "../../libs/i18n";
import {BlockMath, InlineMath} from "../../components/math/Tex";
import Terms from "../../components/math/Terms";
import Proof from "../../components/Proof";
import Pseudocode from "../../components/Pseudocode";
import Source from "../../components/Source";
import TrainingLab from "../../components/lab/TrainingLab";
import {DenoisingScene} from "../../components/lab/scenes_offline";
import python from "../../../../python/rl/offline/diffusion_policy.py?raw";
import typescript from "../../libs/rl/algorithms/offline/diffusion_policy.ts?raw";

const PSEUDOCODE = `D = pairs (observation o, next H expert actions x0)                      # 1
for each gradient step:
    sample a minibatch (o, x0), levels k ~ uniform{1..K}, noise eps ~ N(0, I)
    xk = sqrt(ab[k]) * x0 + sqrt(1 - ab[k]) * eps                              # 2
    one Adam step on the mean of || eps - eps_theta(xk, o, k) ||^2             # 3

to act:  repeat until the rollout ends:
    observe o;  x = N(0, I)
    for k = K .. 1:                                                            # 4
        x0_hat = clip((x - sqrt(1 - ab[k]) * eps_theta(x, o, k)) / sqrt(ab[k]), -1, 1)
        x = posterior mean of (x0_hat, x) + sigma[k] * N(0, I)     no noise at k = 1
    execute the first E of the H actions in x                                  # 5`

const FORWARD = String.raw`q(x^k \mid x^{k-1}) = \mathcal{N}\big(\sqrt{\alpha_k}\, x^{k-1},\, (1 - \alpha_k) I\big) \;\;\Longrightarrow\;\; x^k = \sqrt{\bar\alpha_k}\, x^0 + \sqrt{1 - \bar\alpha_k}\; \varepsilon`
const LOSS = String.raw`L(\theta) = \mathbb{E}_{(o, x^0) \sim D,\; k,\; \varepsilon}\Big[ \big\lVert \varepsilon - \varepsilon_\theta\big(\sqrt{\bar\alpha_k}\, x^0 + \sqrt{1 - \bar\alpha_k}\,\varepsilon,\; o,\; k\big) \big\rVert^2 \Big]`
const REVERSE = String.raw`\begin{gathered} \hat x^0 = \frac{x^k - \sqrt{1 - \bar\alpha_k}\;\varepsilon_\theta(x^k, o, k)}{\sqrt{\bar\alpha_k}} \\[6pt] x^{k-1} = \frac{\sqrt{\bar\alpha_{k-1}}\,(1 - \alpha_k)\, \hat x^0 + \sqrt{\alpha_k}\,(1 - \bar\alpha_{k-1})\, x^k}{1 - \bar\alpha_k} + \sigma_k z, \qquad \sigma_k^2 = \frac{1 - \bar\alpha_{k-1}}{1 - \bar\alpha_k}(1 - \alpha_k) \end{gathered}`
const KL = String.raw`D_{\mathrm{KL}}\big(q(x^{k-1} \mid x^k, x^0) \,\|\, p_\theta(x^{k-1} \mid x^k)\big) = \frac{\lVert \tilde\mu_k - \mu_\theta \rVert^2}{2 \sigma_k^2} = \frac{(1 - \alpha_k)^2}{2 \sigma_k^2\, \alpha_k (1 - \bar\alpha_k)}\, \lVert \varepsilon - \varepsilon_\theta \rVert^2`

const DiffusionPolicyPage = () => {
    const t = useTr()
    return (
        <>
            <T
                en={<p>
                    Ask several people to drive around a pillar and some will pass left, others right. A policy trained with a
                    squared error averages the two and drives at the pillar. Diffusion Policy (Chi et al., 2023) learns the whole
                    distribution of the demonstrated actions. It starts with random numbers and turns them into an
                    action sequence by removing noise in small steps, as image generators do.
                </p>}
                ko={<p>
                    여러 사람에게 기둥을 피해 조종해 달라고 하면 왼쪽으로 가는 사람도 있고 오른쪽으로 가는 사람도 있다. 제곱 오차로 학습한 정책은
                    둘을 평균 내어 기둥을 향해 간다. Diffusion Policy(Chi et al., 2023)는 demonstration에 나온 행동의 분포 전체를 배운다. 난수로
                    시작해서 조금씩 noise를 걷어 내며 행동 시퀀스를 만드는데, 이미지 생성 모델과 같은 방식이다.
                </p>}
            />

            <h2>{t("Several Valid Actions in One State", "한 상태에 옳은 행동이 여럿일 때")}</h2>
            <T
                en={<>
                    <p>For any distribution of expert actions, the prediction with the smallest squared error is the conditional mean:</p>
                    <BlockMath math="\arg\min_{f}\; \mathbb{E}\big[\lVert a - f(o) \rVert^2\big] = \mathbb{E}[a \mid o]"/>
                    <Terms items={[
                        ["o", "observation"],
                        ["a", "expert action"],
                        ["f", "deterministic policy"],
                    ]}/>
                    <p>
                        With half the experts steering up and half down, this mean points straight ahead, an action no expert took.
                        Discretizing the actions or using a mixture of Gaussians helps in low dimensions. The number of bins
                        grows exponentially with the length of the sequence, and mixtures are difficult to fit. A diffusion model
                        represents such distributions without fixing the number of modes in advance.
                    </p>
                </>}
                ko={<>
                    <p>Expert 행동의 분포가 어떤 모양이든, 제곱 오차가 가장 작은 예측은 조건부 평균이다.</p>
                    <BlockMath math="\arg\min_{f}\; \mathbb{E}\big[\lVert a - f(o) \rVert^2\big] = \mathbb{E}[a \mid o]"/>
                    <Terms items={[
                        ["o", "observation"],
                        ["a", "expert의 행동"],
                        ["f", "deterministic한 정책"],
                    ]}/>
                    <p>
                        Expert의 절반이 위로, 절반이 아래로 꺾는다면 평균은 똑바로 앞을 향한다. 아무도 하지 않은 행동이다. 차원이 낮으면 행동을
                        이산화하거나 Gaussian mixture를 쓸 수 있다. 하지만 구간의 수는 시퀀스 길이에 따라 지수적으로 늘고, mixture는 맞추기가
                        까다롭다. Diffusion model은 mode의 개수를 미리 정하지 않고도 이런 분포를 나타낸다.
                    </p>
                </>}
            />

            <h2>{t("Denoising an Action Sequence", "Action sequence의 denoising")}</h2>
            <T
                en={<>
                    <p>
                        Let <InlineMath math="x^0"/> be an action sequence, the next <InlineMath math="H"/> expert actions written as one
                        vector. The forward process mixes it with Gaussian noise in <InlineMath math="K"/> steps. A sum of
                        independent Gaussians is Gaussian, so any level can be reached in one jump:
                    </p>
                    <BlockMath math={FORWARD}/>
                    <Terms items={[
                        ["x^k", <><strong>new term</strong>: action sequence at noise level k; k = 0 is clean, k = K almost pure noise</>],
                        ["\\alpha_k", <><strong>new term</strong>: share of the signal variance kept in step k</>],
                        ["\\bar\\alpha_k", "product α₁ ⋯ αₖ, set by a cosine schedule (Nichol & Dhariwal, 2021)"],
                        ["\\varepsilon", "standard Gaussian noise of the same size as the action sequence"],
                        ["I", "identity matrix"],
                    ]}/>
                    <p>
                        To go backwards, one has to know the noise. A network predicts it from the noisy action sequence, the observation, and
                        the level (Ho et al., 2020):
                    </p>
                    <BlockMath math={LOSS}/>
                    <Terms items={[
                        ["\\varepsilon_\\theta", <><strong>new term</strong>: noise-prediction network with weights θ</>],
                        ["\\varepsilon", "noise that was mixed in, the regression target"],
                        ["o", "observation; it is never noised"],
                        ["k", "level, drawn uniformly from 1 to K"],
                        ["\\bar\\alpha_k", "remaining signal at level k"],
                        ["D", "demonstrations, cut into action sequences"],
                    ]}/>
                    <p>
                        This is a squared error too. Its mean is harmless here: at a high noise level the average over both sides is
                        only a small correction, and as the noise shrinks, the noisy action sequence itself reveals which side it belongs to.
                        Sampling starts from Gaussian noise and applies, for <InlineMath math="k = K, \ldots, 1"/>,
                    </p>
                    <BlockMath math={REVERSE}/>
                    <Terms items={[
                        ["\\hat x^0", "current guess of the clean action sequence; clipped to the range of the commands"],
                        ["x^k, x^{k-1}", "action sequence before and after the step"],
                        ["\\varepsilon_\\theta(x^k, o, k)", "predicted noise"],
                        ["\\alpha_k, \\bar\\alpha_k", "noise schedule"],
                        ["\\sigma_k", "standard deviation of the fresh noise; 0 at k = 1"],
                        ["z", "new standard Gaussian noise"],
                    ]}/>
                    <p>
                        The starting noise and the fresh noise decide on which side the action sequence ends. The policy predicts{" "}
                        <InlineMath math="H = 8"/> actions, executes the first <InlineMath math="E = 4"/>, and plans again. This is
                        receding horizon control. A longer executed part commits to one side. A shorter one reacts faster to
                        disturbances but may switch sides.
                    </p>
                </>}
                ko={<>
                    <p>
                        Expert의 다음 행동 <InlineMath math="H"/>개를 벡터 하나로 이은 것을 action sequence라고 하고 <InlineMath math="x^0"/>로 쓴다.
                        Forward process는 여기에 Gaussian noise를 <InlineMath math="K"/>단계에 걸쳐 섞는다. 독립인 Gaussian의 합은 다시
                        Gaussian이므로 어느 단계든 한 번에 건너뛸 수 있다.
                    </p>
                    <BlockMath math={FORWARD}/>
                    <Terms items={[
                        ["x^k", <><strong>새로 추가된 항</strong>. noise level이 k인 action sequence. k = 0이면 깨끗하고 k = K이면 거의 noise뿐이다</>],
                        ["\\alpha_k", <><strong>새로 추가된 항</strong>. k번째 단계에서 남기는 신호 분산의 비율</>],
                        ["\\bar\\alpha_k", "α₁, …, αₖ를 모두 곱한 값. cosine schedule로 정한다(Nichol & Dhariwal, 2021)"],
                        ["\\varepsilon", "action sequence와 크기가 같은 표준 Gaussian noise"],
                        ["I", "identity matrix"],
                    ]}/>
                    <p>
                        거꾸로 가려면 섞인 noise를 알아야 한다. 신경망이 noise가 섞인 action sequence와 observation, noise level을 보고 noise를 예측한다(Ho et
                        al., 2020).
                    </p>
                    <BlockMath math={LOSS}/>
                    <Terms items={[
                        ["\\varepsilon_\\theta", <><strong>새로 추가된 항</strong>. noise를 예측하는 신경망. 가중치는 θ</>],
                        ["\\varepsilon", "실제로 섞은 noise. 회귀의 target이다"],
                        ["o", "observation. 여기에는 noise를 섞지 않는다"],
                        ["k", "1과 K 사이에서 균등하게 뽑은 noise level"],
                        ["\\bar\\alpha_k", "k단계에 남아 있는 신호의 비율"],
                        ["D", "demonstration을 action sequence로 자른 데이터"],
                    ]}/>
                    <p>
                        이것도 제곱 오차지만 여기서는 평균을 내도 문제가 없다. Noise가 많을 때 양쪽의 평균은 작은 보정일 뿐이고, noise가 줄어들면
                        action sequence 자체가 어느 쪽에 속하는지 드러낸다. 행동을 만들 때는 Gaussian noise로 시작해서{" "}
                        <InlineMath math="k = K, \ldots, 1"/> 순서로 다음 식을 적용한다.
                    </p>
                    <BlockMath math={REVERSE}/>
                    <Terms items={[
                        ["\\hat x^0", "깨끗한 action sequence의 현재 추정. 명령의 범위 안으로 자른다"],
                        ["x^k, x^{k-1}", "이번 단계를 거치기 전과 후의 action sequence"],
                        ["\\varepsilon_\\theta(x^k, o, k)", "예측한 noise"],
                        ["\\alpha_k, \\bar\\alpha_k", "noise schedule"],
                        ["\\sigma_k", "새로 더하는 noise의 표준편차. k = 1에서는 0이다"],
                        ["z", "새로 뽑은 표준 Gaussian noise"],
                    ]}/>
                    <p>
                        어느 쪽으로 갈지는 처음의 noise와 도중에 더한 noise가 정한다. 정책은 행동을 <InlineMath math="H = 8"/>개 예측하고 앞의{" "}
                        <InlineMath math="E = 4"/>개만 실행한 뒤 다시 예측한다. 이것이 receding horizon control이다. 길게 실행하면 한쪽을 정하고
                        끝까지 간다. 짧게 실행하면 외란에 빨리 반응하지만 도중에 마음을 바꿀 수 있다.
                    </p>
                </>}
            />

            <Proof title={t("The jump to level k and the posterior", "k단계로 건너뛰는 식과 posterior")}>
                <T
                    en={<p>
                        <strong>The jump.</strong> The claim{" "}
                        <InlineMath math="x^k = \sqrt{\bar\alpha_k}\, x^0 + \sqrt{1 - \bar\alpha_k}\, \varepsilon"/> with{" "}
                        <InlineMath math="\bar\alpha_k = \alpha_1 \cdots \alpha_k"/> holds for <InlineMath math="k = 1"/> by
                        definition. Assume it for <InlineMath math="k - 1"/> and take one more step with new noise{" "}
                        <InlineMath math="\varepsilon'"/>:
                    </p>}
                    ko={<p>
                        <strong>건너뛰는 식.</strong> <InlineMath math="\bar\alpha_k = \alpha_1 \cdots \alpha_k"/>일 때{" "}
                        <InlineMath math="x^k = \sqrt{\bar\alpha_k}\, x^0 + \sqrt{1 - \bar\alpha_k}\, \varepsilon"/>임을 보인다.{" "}
                        <InlineMath math="k = 1"/>이면 정의 그대로다. <InlineMath math="k - 1"/>에서 성립한다고 가정하고 새 noise{" "}
                        <InlineMath math="\varepsilon'"/>으로 한 단계를 더 간다.
                    </p>}
                />
                <BlockMath math="x^k = \sqrt{\alpha_k}\, x^{k-1} + \sqrt{1 - \alpha_k}\, \varepsilon' = \sqrt{\alpha_k \bar\alpha_{k-1}}\, x^0 + \underbrace{\sqrt{\alpha_k (1 - \bar\alpha_{k-1})}\, \varepsilon + \sqrt{1 - \alpha_k}\, \varepsilon'}_{\text{variance } \alpha_k - \bar\alpha_k + 1 - \alpha_k \,=\, 1 - \bar\alpha_k}"/>
                <Terms items={[
                    ["x^k, x^0", t("noisy and clean action sequence", "noise가 섞인 action sequence와 원래의 action sequence")],
                    ["\\alpha_k", t("share of the variance kept in step k", "k번째 단계에서 남기는 분산의 비율")],
                    ["\\bar\\alpha_k", <T en={<>product of <InlineMath math="\alpha_1, \ldots, \alpha_k"/></>} ko={<><InlineMath math="\alpha_1, \ldots, \alpha_k"/>의 곱</>}/>],
                    ["\\varepsilon, \\varepsilon'", t("independent standard Gaussian vectors", "서로 독립인 표준 Gaussian 벡터")],
                ]}/>
                <T
                    en={<>
                        <p>
                            Two independent Gaussian vectors with mean 0 add to a Gaussian vector whose variance is the sum,
                            which proves the claim.
                        </p>
                        <p>
                            <strong>The posterior.</strong> By Bayes' rule and the Markov property,{" "}
                            <InlineMath math="q(x^{k-1} \mid x^k, x^0) \propto q(x^k \mid x^{k-1})\, q(x^{k-1} \mid x^0)"/>.
                            Both factors are Gaussian. Twice the negative logarithm, as a function of{" "}
                            <InlineMath math="x = x^{k-1}"/>, is
                        </p>
                    </>}
                    ko={<>
                        <p>
                            평균이 0인 독립 Gaussian 벡터 둘을 더하면 분산이 합과 같은 Gaussian 벡터가 되므로 증명이 끝난다.
                        </p>
                        <p>
                            <strong>Posterior.</strong> Bayes 정리와 Markov 성질에 따라{" "}
                            <InlineMath math="q(x^{k-1} \mid x^k, x^0) \propto q(x^k \mid x^{k-1})\, q(x^{k-1} \mid x^0)"/>이다. 두
                            인수 모두 Gaussian이다. 로그에 <InlineMath math="-2"/>를 곱해 <InlineMath math="x = x^{k-1}"/>의 함수로 쓰면 다음과 같다.
                        </p>
                    </>}
                />
                <BlockMath math="\begin{gathered} \frac{\lVert x^k - \sqrt{\alpha_k}\, x \rVert^2}{1 - \alpha_k} + \frac{\lVert x - \sqrt{\bar\alpha_{k-1}}\, x^0 \rVert^2}{1 - \bar\alpha_{k-1}} \\[6pt] = \Big( \underbrace{\frac{\alpha_k}{1 - \alpha_k} + \frac{1}{1 - \bar\alpha_{k-1}}}_{1/\sigma_k^2} \Big) \lVert x \rVert^2 - 2 \Big( \frac{\sqrt{\alpha_k}\, x^k}{1 - \alpha_k} + \frac{\sqrt{\bar\alpha_{k-1}}\, x^0}{1 - \bar\alpha_{k-1}} \Big) \cdot x + \text{const} \end{gathered}"/>
                <Terms items={[
                    ["x", t("the unknown sequence at level k − 1", "구하려는 k − 1단계의 sequence")],
                    ["x^k, x^0", t("the two sequences that are given", "주어진 두 sequence")],
                    ["\\alpha_k, \\bar\\alpha_{k-1}", "noise schedule"],
                    ["1/\\sigma_k^2", t("precision of the posterior", "posterior의 precision(분산의 역수)")],
                ]}/>
                <T
                    en={<p>
                        The coefficient of <InlineMath math="\lVert x \rVert^2"/> is the inverse variance. Its two fractions
                        have the numerator{" "}
                        <InlineMath math="\alpha_k (1 - \bar\alpha_{k-1}) + 1 - \alpha_k = 1 - \bar\alpha_k"/> over the
                        common denominator, so{" "}
                        <InlineMath math="\sigma_k^2 = \frac{(1 - \alpha_k)(1 - \bar\alpha_{k-1})}{1 - \bar\alpha_k}"/>. The
                        mean is <InlineMath math="\sigma_k^2"/> times the second bracket. Multiplying out gives the two
                        coefficients in the reverse step above. <InlineMath math="\blacksquare"/>
                    </p>}
                    ko={<p>
                        <InlineMath math="\lVert x \rVert^2"/>의 계수가 분산의 역수다. 두 분수를 통분하면 분자가{" "}
                        <InlineMath math="\alpha_k (1 - \bar\alpha_{k-1}) + 1 - \alpha_k = 1 - \bar\alpha_k"/>이므로{" "}
                        <InlineMath math="\sigma_k^2 = \frac{(1 - \alpha_k)(1 - \bar\alpha_{k-1})}{1 - \bar\alpha_k}"/>이다.
                        평균은 두 번째 괄호에 <InlineMath math="\sigma_k^2"/>을 곱한 값이고, 정리하면 위의 reverse step에 나온 두 계수가 된다.{" "}
                        <InlineMath math="\blacksquare"/>
                    </p>}
                />
            </Proof>

            <h2>{t("One Reverse Step with Numbers", "숫자로 계산한 reverse step")}</h2>
            <T
                en={<p>
                    Let the action be a single number that is <InlineMath math="-1"/> or <InlineMath math="+1"/> with equal
                    probability, passing left or right. For this distribution the best noise prediction is known exactly.
                    Given <InlineMath math="x^k"/>, the two cases have likelihoods proportional to{" "}
                    <InlineMath math="\exp\big(-\tfrac{(x^k \mp \sqrt{\bar\alpha_k})^2}{2(1 - \bar\alpha_k)}\big)"/>, and
                    the conditional mean of the clean action is
                </p>}
                ko={<p>
                    행동이 숫자 하나이고 1/2의 확률로 <InlineMath math="-1"/>이나 <InlineMath math="+1"/>, 즉 왼쪽이나 오른쪽이라고 하자. 이 분포에서는 가장 좋은
                    noise 예측을 정확히 알 수 있다. <InlineMath math="x^k"/>가 주어졌을 때 두 경우의 likelihood는{" "}
                    <InlineMath math="\exp\big(-\tfrac{(x^k \mp \sqrt{\bar\alpha_k})^2}{2(1 - \bar\alpha_k)}\big)"/>에 비례하고,
                    원래 행동의 조건부 평균은 다음과 같다.
                </p>}
            />
            <BlockMath math="\hat x^0(x^k) = \mathbb{E}[x^0 \mid x^k] = \tanh\Big( \frac{\sqrt{\bar\alpha_k}\; x^k}{1 - \bar\alpha_k} \Big), \qquad \hat\varepsilon = \frac{x^k - \sqrt{\bar\alpha_k}\, \hat x^0}{\sqrt{1 - \bar\alpha_k}}"/>
            <Terms items={[
                ["\\hat x^0", t("estimate of the clean action", "원래 행동의 추정값")],
                ["\\hat\\varepsilon", t("noise prediction of a perfectly trained network", "완벽하게 학습한 신경망의 noise 예측")],
                ["x^k", t("noisy action at level k", "k단계의 noise가 섞인 행동")],
                ["\\bar\\alpha_k", t("share of the variance that comes from the data", "데이터에서 온 분산의 비율")],
            ]}/>
            <T
                en={<>
                    <p>
                        Take <InlineMath math="\bar\alpha_k = 0.36"/>, <InlineMath math="\bar\alpha_{k-1} = 0.64"/> and{" "}
                        <InlineMath math="x^k = 0.5"/>. Then <InlineMath math="\alpha_k = 0.36/0.64 = 0.5625"/>.
                    </p>
                    <ol>
                        <li>
                            The estimate is <InlineMath math="\hat x^0 = \tanh(0.6 \cdot 0.5 / 0.64) = \tanh(0.469) = 0.437"/>.
                            The sample leans toward the right, but at this noise level the left is still likely.
                        </li>
                        <li>
                            The noise is <InlineMath math="\hat\varepsilon = (0.5 - 0.6 \cdot 0.437)/0.8 = 0.297"/>.
                        </li>
                        <li>
                            The coefficients are <InlineMath math="0.8 \cdot 0.4375 / 0.64 = 0.547"/> for{" "}
                            <InlineMath math="\hat x^0"/> and <InlineMath math="0.75 \cdot 0.36 / 0.64 = 0.422"/> for{" "}
                            <InlineMath math="x^k"/>. The mean is{" "}
                            <InlineMath math="0.547 \cdot 0.437 + 0.422 \cdot 0.5 = 0.450"/>.
                        </li>
                        <li>
                            The variance is <InlineMath math="\sigma_k^2 = \tfrac{0.36}{0.64} \cdot 0.4375 = 0.246"/>, so{" "}
                            <InlineMath math="x^{k-1} = 0.450 + 0.496\, z"/>.
                        </li>
                    </ol>
                    <p>
                        At the next level the argument of the hyperbolic tangent is larger for the same position, since{" "}
                        <InlineMath math="\sqrt{\bar\alpha}/(1 - \bar\alpha)"/> rises from 0.94 to 2.22. The estimate moves
                        toward <InlineMath math="\pm 1"/>, and the sample commits to one side. A squared-error policy
                        corresponds to the estimate at <InlineMath math="k = K"/>. There{" "}
                        <InlineMath math="\bar\alpha \approx 0"/> and <InlineMath math="\hat x^0 \approx 0"/>, the mean of both
                        sides.
                    </p>
                </>}
                ko={<>
                    <p>
                        <InlineMath math="\bar\alpha_k = 0.36"/>, <InlineMath math="\bar\alpha_{k-1} = 0.64"/>,{" "}
                        <InlineMath math="x^k = 0.5"/>라고 하자. 그러면 <InlineMath math="\alpha_k = 0.36/0.64 = 0.5625"/>다.
                    </p>
                    <ol>
                        <li>
                            추정값은 <InlineMath math="\hat x^0 = \tanh(0.6 \cdot 0.5 / 0.64) = \tanh(0.469) = 0.437"/>이다. 오른쪽으로
                            기울었지만 noise가 이만큼 남아 있으면 왼쪽일 가능성도 크다.
                        </li>
                        <li>
                            Noise는 <InlineMath math="\hat\varepsilon = (0.5 - 0.6 \cdot 0.437)/0.8 = 0.297"/>이다.
                        </li>
                        <li>
                            계수는 <InlineMath math="\hat x^0"/>에 <InlineMath math="0.8 \cdot 0.4375 / 0.64 = 0.547"/>,{" "}
                            <InlineMath math="x^k"/>에 <InlineMath math="0.75 \cdot 0.36 / 0.64 = 0.422"/>다. 평균은{" "}
                            <InlineMath math="0.547 \cdot 0.437 + 0.422 \cdot 0.5 = 0.450"/>이다.
                        </li>
                        <li>
                            분산은 <InlineMath math="\sigma_k^2 = \tfrac{0.36}{0.64} \cdot 0.4375 = 0.246"/>이므로{" "}
                            <InlineMath math="x^{k-1} = 0.450 + 0.496\, z"/>다.
                        </li>
                    </ol>
                    <p>
                        다음 단계에서는 <InlineMath math="\sqrt{\bar\alpha}/(1 - \bar\alpha)"/>가 0.94에서 2.22로 커지므로 같은 위치라도 tanh에 들어가는
                        값이 커진다. 추정값은 <InlineMath math="\pm 1"/>에 가까워지고 sample은 한쪽으로 정해진다. 제곱 오차로 학습한 정책은{" "}
                        <InlineMath math="k = K"/>에서의 추정값에 해당한다. 이때는 <InlineMath math="\bar\alpha \approx 0"/>이므로{" "}
                        <InlineMath math="\hat x^0 \approx 0"/>, 곧 두 방향의 평균이 나온다.
                    </p>
                </>}
            />

            <h2>{t("Sampling with Fewer Steps", "더 적은 단계로 sampling하기")}</h2>
            <T
                en={<p>
                    The loss uses only the marginal distribution of <InlineMath math="x^k"/> given <InlineMath math="x^0"/>{" "}
                    and never the step from one level to the next. Song et al. (2021) exploit this freedom in denoising
                    diffusion implicit models (DDIM). For any two levels <InlineMath math="j < k"/> and any{" "}
                    <InlineMath math="\sigma"/> with <InlineMath math="0 \le \sigma^2 \le 1 - \bar\alpha_j"/>, define
                </p>}
                ko={<p>
                    손실에는 <InlineMath math="x^0"/>가 주어졌을 때 <InlineMath math="x^k"/>의 분포만 쓰이고, 한 단계에서 다음 단계로 가는 과정은 쓰이지 않는다.
                    Song et al.(2021)의 denoising diffusion implicit models(DDIM)는 이 자유를 이용한다. 두 단계{" "}
                    <InlineMath math="j < k"/>와 <InlineMath math="0 \le \sigma^2 \le 1 - \bar\alpha_j"/>인{" "}
                    <InlineMath math="\sigma"/>에 대해 다음과 같이 정의한다.
                </p>}
            />
            <BlockMath math="x^{j} = \sqrt{\bar\alpha_j}\; \hat x^0 + \sqrt{1 - \bar\alpha_j - \sigma^2}\; \varepsilon_\theta(x^k, o, k) + \sigma z"/>
            <Terms items={[
                ["x^j", t("sequence at the lower level j, which need not be k − 1", "더 낮은 단계 j의 sequence. j가 k − 1일 필요는 없다")],
                ["\\hat x^0", <T en={<>estimate of the clean sequence, computed from <InlineMath math="x^k"/></>} ko={<><InlineMath math="x^k"/>로 구한 원래 sequence의 추정값</>}/>],
                ["\\varepsilon_\\theta(x^k, o, k)", t("predicted noise", "예측한 noise")],
                ["\\sigma", <T en={<><strong>new term</strong>: free choice of the new noise; 0 gives a deterministic sampler</>} ko={<><strong>새로 추가된 항</strong>. 자유롭게 정하는 새 noise의 크기. 0이면 deterministic sampler가 된다</>}/>],
                ["z", t("standard Gaussian noise", "표준 Gaussian noise")],
                ["\\bar\\alpha_j", t("noise schedule at level j", "j단계의 noise schedule")],
            ]}/>
            <T
                en={<>
                    <p>
                        With the true <InlineMath math="x^0"/> and <InlineMath math="\varepsilon"/> in place of the estimates,{" "}
                        <InlineMath math="x^j"/> has mean <InlineMath math="\sqrt{\bar\alpha_j}\, x^0"/> and variance{" "}
                        <InlineMath math="(1 - \bar\alpha_j - \sigma^2) + \sigma^2 = 1 - \bar\alpha_j"/>. This is the marginal
                        that the network was trained on, for every <InlineMath math="\sigma"/> and every <InlineMath math="j"/>.
                        For <InlineMath math="j = k - 1"/> and <InlineMath math="\sigma = \sigma_k"/> the square root becomes{" "}
                        <InlineMath math="\sqrt{\alpha_k}\,(1 - \bar\alpha_{k-1})/\sqrt{1 - \bar\alpha_k}"/>, and the formula is
                        the reverse step of DDPM. In the example above the mean is again 0.450. With{" "}
                        <InlineMath math="\sigma = 0"/> the result is{" "}
                        <InlineMath math="0.8 \cdot 0.437 + 0.6 \cdot 0.297 = 0.528"/> without any noise.
                    </p>
                    <p>
                        A trained network can thus be sampled on a subset of the levels. The price is an error, since{" "}
                        <InlineMath math="\hat x^0"/> is held constant over a longer jump. For the two-point distribution, with
                        the exact estimate and the schedule of this page (<InlineMath math="K = 20"/>), 200,000 samples gave:
                    </p>
                </>}
                ko={<>
                    <p>
                        추정값 대신 참값 <InlineMath math="x^0"/>와 <InlineMath math="\varepsilon"/>을 넣으면 <InlineMath math="x^j"/>의 평균은{" "}
                        <InlineMath math="\sqrt{\bar\alpha_j}\, x^0"/>이고 분산은{" "}
                        <InlineMath math="(1 - \bar\alpha_j - \sigma^2) + \sigma^2 = 1 - \bar\alpha_j"/>다. 어떤{" "}
                        <InlineMath math="\sigma"/>와 <InlineMath math="j"/>를 쓰더라도 신경망이 학습한 분포와 같다.{" "}
                        <InlineMath math="j = k - 1"/>이고 <InlineMath math="\sigma = \sigma_k"/>이면 제곱근이{" "}
                        <InlineMath math="\sqrt{\alpha_k}\,(1 - \bar\alpha_{k-1})/\sqrt{1 - \bar\alpha_k}"/>가 되어 DDPM의 reverse
                        step과 같아진다. 위의 예에서도 평균이 똑같이 0.450이다. <InlineMath math="\sigma = 0"/>이면 noise 없이{" "}
                        <InlineMath math="0.8 \cdot 0.437 + 0.6 \cdot 0.297 = 0.528"/>이 된다.
                    </p>
                    <p>
                        따라서 학습한 신경망으로 일부 단계만 골라 sampling할 수 있다. 대신 더 멀리 건너뛰는 동안 <InlineMath math="\hat x^0"/>를 고정하므로 오차가 생긴다.
                        행동이 <InlineMath math="\pm 1"/>인 분포에서 정확한 추정값과 이 페이지의 schedule(<InlineMath math="K = 20"/>)로 sample
                        200,000개를 뽑은 결과는 다음과 같다.
                    </p>
                </>}
            />
            <div className="overflow-x-auto">
                <table>
                    <thead><tr><th>Sampler</th><th>{t("Network evaluations", "신경망 계산 횟수")}</th><th>{t("Share within 0.1 of ±1", "±1에서 0.1 이내인 비율")}</th><th><T en={<>Mean of <InlineMath math="\lvert x \rvert"/></>} ko={<><InlineMath math="\lvert x \rvert"/>의 평균</>}/></th></tr></thead>
                    <tbody>
                    <tr><td>DDPM</td><td>20</td><td>100%</td><td>1.00</td></tr>
                    <tr><td>DDIM</td><td>20</td><td>100%</td><td>1.00</td></tr>
                    <tr><td>DDIM</td><td>5</td><td>92%</td><td>0.96</td></tr>
                    <tr><td>DDIM</td><td>2</td><td>14%</td><td>0.55</td></tr>
                    <tr><td>DDIM</td><td>1</td><td>0%</td><td>0.00</td></tr>
                    </tbody>
                </table>
            </div>
            <T
                en={<p>
                    One step returns the average of the two sides, the failure of the squared-error policy. Chi et al. train
                    with 100 levels and sample with 10 DDIM steps in their real-time experiments, which takes 0.1 s on their
                    hardware.
                </p>}
                ko={<p>
                    한 단계만 쓰면 두 방향의 평균이 나온다. 제곱 오차로 학습한 정책의 실패와 같다. Chi et al.은 실시간 실험에서 100단계로 학습하고 DDIM 10단계로 sampling하며,
                    이들의 하드웨어에서 0.1초가 걸린다.
                </p>}
            />

            <h2>{t("Receding Horizon Control", "Receding horizon control")}</h2>
            <T
                en={<>
                    <p>
                        The paper separates three lengths. The observation horizon <InlineMath math="T_o"/> is the number of
                        recent observations given to the network, the prediction horizon <InlineMath math="T_p"/> the number of
                        predicted actions, and the action horizon <InlineMath math="T_a \le T_p"/> the number that is executed
                        before the next prediction. On this page <InlineMath math="T_o = 1"/>, <InlineMath math="T_p = H = 8"/>{" "}
                        and <InlineMath math="T_a = E = 4"/>.
                    </p>
                    <p>
                        Predicting a sequence makes the actions consistent. If each time step were sampled alone, one step could
                        choose the left and the next the right. A sequence is drawn as one vector, so its actions belong to the
                        same demonstration mode. With <InlineMath math="T_a = 1"/> this advantage is lost between predictions.
                        With <InlineMath math="T_a = T_p"/> the robot acts without feedback for the whole sequence. The authors
                        find that <InlineMath math="T_a = 8"/> works best for most of their tasks.
                    </p>
                    <p>
                        The action horizon also hides the computation time. Suppose that sampling takes 0.1 s and the robot
                        executes 10 actions per second. During one prediction the robot performs one action of the old sequence,
                        so the first action of the new sequence is already in the past. For <InlineMath math="T_a = 1"/> the
                        robot would have to wait before every action. With <InlineMath math="T_a = 8"/>, one prediction per 0.8
                        s suffices.
                    </p>
                    <p>
                        The authors also find that position commands work better than velocity commands with this method. Two
                        reasons they give are that multimodality is more pronounced in positions and that errors in velocities
                        accumulate.
                    </p>
                </>}
                ko={<>
                    <p>
                        논문은 세 가지 길이를 구별한다. Observation horizon <InlineMath math="T_o"/>는 신경망에 넣는 최근 관측의 수, prediction horizon{" "}
                        <InlineMath math="T_p"/>는 예측하는 행동의 수, action horizon <InlineMath math="T_a \le T_p"/>는 다시 예측하기 전까지 실행하는
                        행동의 수다. 이 페이지에서는 <InlineMath math="T_o = 1"/>, <InlineMath math="T_p = H = 8"/>,{" "}
                        <InlineMath math="T_a = E = 4"/>다.
                    </p>
                    <p>
                        행동을 여러 개 묶어서 예측하면 서로 일관성이 생긴다. 시각마다 따로 뽑으면 한 번은 왼쪽을, 다음에는 오른쪽을 고를 수 있다. Sequence 하나를 벡터로 뽑으면 그 안의 행동은 같은
                        mode에 속한다. <InlineMath math="T_a = 1"/>이면 예측과 예측 사이에서 이 장점이 사라지고, <InlineMath math="T_a = T_p"/>이면
                        sequence가 끝날 때까지 feedback 없이 움직인다. 저자들은 대부분의 과제에서 <InlineMath math="T_a = 8"/>이 가장 좋았다고 보고한다.
                    </p>
                    <p>
                        Action horizon은 계산 시간도 감춰 준다. Sampling에 0.1초가 걸리고 로봇이 1초에 행동 10개를 실행한다고 하자. 예측하는 동안 로봇은 예전 sequence의 행동
                        하나를 하므로, 새 sequence의 첫 행동은 이미 지난 시각의 것이다. <InlineMath math="T_a = 1"/>이면 행동할 때마다 기다려야 한다.{" "}
                        <InlineMath math="T_a = 8"/>이면 0.8초에 한 번만 예측하면 된다.
                    </p>
                    <p>
                        저자들은 이 방법에서 속도 명령보다 위치 명령이 더 잘 된다는 것도 발견했다. 위치에서 multimodality가 더 뚜렷하고, 속도의 오차는 누적된다는 두 가지 이유를 든다.
                    </p>
                </>}
            />

            <h2>{t("Properties and Complexity", "성질과 복잡도")}</h2>
            <T
                en={<ul>
                    <li><strong>Stable training.</strong> The loss is a regression with a known target. An energy-based policy has to
                        estimate a normalizing constant, which drops out here.</li>
                    <li><strong>Still imitation.</strong> There is no reward. The policy reproduces the demonstrations, including
                        poor ones, and suffers from distribution shift like behavior cloning.</li>
                    <li><strong>Slow at run time.</strong> One action sequence needs <InlineMath math="K"/> network evaluations instead of
                        one. Executing several actions per action sequence spreads the cost, and samplers with fewer steps exist.</li>
                    <li><strong>Cost</strong>: a training step costs the same as for a squared-error policy with a slightly larger
                        input.</li>
                </ul>}
                ko={<ul>
                    <li><strong>학습이 안정적이다.</strong> 정답을 아는 회귀이기 때문이다. Energy-based 정책은 normalizing constant를 추정해야
                        하지만 여기서는 그 항이 사라진다.</li>
                    <li><strong>여전히 imitation이다.</strong> 보상이 없다. 나쁜 demonstration도 그대로 재현하고, behavior cloning처럼 distribution shift의
                        영향을 받는다.</li>
                    <li><strong>실행이 느리다.</strong> Action sequence 하나에 신경망을 <InlineMath math="K"/>번 계산한다. Action sequence마다 행동을 여러 개
                        실행하면 부담이 나뉘고, 단계 수를 줄인 sampler도 있다.</li>
                    <li><strong>비용</strong>: 학습 한 스텝의 비용은 제곱 오차로 배우는 정책과 비슷하다. 입력만 조금 더 크다.</li>
                </ul>}
            />

            <h2>{t("The Algorithm", "알고리즘")}</h2>
            <T
                en={<p>
                    Training never runs the reverse process. It draws one level per example and fits the noise. The paper uses a
                    convolutional network or a transformer and camera images. Here a plain MLP receives the position of the robot,
                    the noisy action sequence, and the level as a one-hot vector.
                </p>}
                ko={<p>
                    학습할 때는 reverse process를 돌리지 않는다. 예제마다 level 하나를 뽑아 noise를 맞춘다. 원 논문은 convolution 신경망이나
                    transformer에 카메라 영상을 넣는다. 여기서는 평범한 MLP가 로봇의 위치, noise가 섞인 action sequence, one-hot으로 나타낸 level을 받는다.
                </p>}
            />
            <Pseudocode code={PSEUDOCODE}/>
            <T
                en={<ol>
                    <li>Cut the trajectories into overlapping action sequences and pad the end with zeros. Actions must be scaled to{" "}
                        <InlineMath math="[-1, 1]"/>. Otherwise the noise schedule does not fit the data.</li>
                    <li>Jump directly to level <InlineMath math="k"/>.</li>
                    <li>Predict the noise. The step size decays, and sampling uses a running average of the weights, because
                        single iterates produce visibly different samples.</li>
                    <li>Remove the noise step by step. A common mistake is an index shift between the schedule in training and in
                        sampling. The loss looks fine and the samples are noise.</li>
                    <li>Execute only the first part of the action sequence, then observe again.</li>
                </ol>}
                ko={<ol>
                    <li>Trajectory를 서로 겹치는 action sequence로 자르고 끝은 0으로 채운다. 행동의 범위는 <InlineMath math="[-1, 1]"/>로 맞춰야 한다. 그러지
                        않으면 noise schedule이 데이터와 맞지 않는다.</li>
                    <li><InlineMath math="k"/>단계로 한 번에 건너뛴다.</li>
                    <li>Noise를 예측한다. Step size는 차츰 줄인다. 가중치는 갱신할 때마다 흔들려서 sample도 눈에 띄게 달라지므로, 행동을 만들
                        때는 가중치의 이동 평균을 쓴다.</li>
                    <li>Noise를 한 단계씩 걷어 낸다. 학습할 때와 행동을 만들 때 schedule의 첨자가 한 칸 어긋나는 실수가 흔하다. 손실은
                        멀쩡한데 결과는 noise로 나온다.</li>
                    <li>Action sequence의 앞부분만 실행하고 다시 observation을 받는다.</li>
                </ol>}
            />

            <Proof title={t("The bound on the log-likelihood as a sum over the levels", "단계별 합으로 쓴 log-likelihood의 상한")}>
                <T
                    en={<p>
                        Write <InlineMath math="x^{1:K}"/> for all noisy levels. Insert{" "}
                        <InlineMath math="q(x^{1:K} \mid x^0)"/> into the marginal likelihood and apply the inequality of
                        Jensen to the convex function <InlineMath math="-\log"/>:
                    </p>}
                    ko={<p>
                        Noise가 섞인 모든 단계를 <InlineMath math="x^{1:K}"/>로 쓴다. Marginal likelihood에{" "}
                        <InlineMath math="q(x^{1:K} \mid x^0)"/>를 넣고 convex 함수인 <InlineMath math="-\log"/>에 Jensen 부등식을
                        적용한다.
                    </p>}
                />
                <BlockMath math="-\log p_\theta(x^0) = -\log \mathbb{E}_q\Big[ \frac{p_\theta(x^{0:K})}{q(x^{1:K} \mid x^0)} \Big] \le \mathbb{E}_q\Big[ -\log p(x^K) - \sum_{k=1}^{K} \log \frac{p_\theta(x^{k-1} \mid x^k)}{q(x^k \mid x^{k-1})} \Big]"/>
                <Terms items={[
                    ["p_\\theta(x^{0:K})", <T en={<>joint density of the reverse process, <InlineMath math="p(x^K) \prod_k p_\theta(x^{k-1} \mid x^k)"/></>} ko={<>reverse process의 결합 확률밀도 <InlineMath math="p(x^K) \prod_k p_\theta(x^{k-1} \mid x^k)"/></>}/>],
                    ["q(x^{1:K} \\mid x^0)", t("forward process; it has no parameters", "forward process. 학습할 파라미터가 없다")],
                    ["p(x^K)", t("standard Gaussian from which sampling starts", "sampling을 시작하는 표준 Gaussian")],
                    ["\\mathbb{E}_q", t("expectation over the forward process", "forward process에 대한 기댓값")],
                ]}/>
                <T
                    en={<p>
                        For <InlineMath math="k \ge 2"/>, Bayes' rule reverses the forward step,{" "}
                        <InlineMath math="q(x^k \mid x^{k-1}) = q(x^{k-1} \mid x^k, x^0)\, q(x^k \mid x^0) / q(x^{k-1} \mid x^0)"/>.
                        In the sum of logarithms the ratios <InlineMath math="q(x^k \mid x^0)/q(x^{k-1} \mid x^0)"/>{" "}
                        telescope to <InlineMath math="q(x^K \mid x^0)/q(x^1 \mid x^0)"/>. The factor{" "}
                        <InlineMath math="q(x^1 \mid x^0)"/> cancels against the term <InlineMath math="k = 1"/>. What
                        remains is
                    </p>}
                    ko={<p>
                        <InlineMath math="k \ge 2"/>에서는 Bayes 정리로 forward step의 방향을 바꾼다.{" "}
                        <InlineMath math="q(x^k \mid x^{k-1}) = q(x^{k-1} \mid x^k, x^0)\, q(x^k \mid x^0) / q(x^{k-1} \mid x^0)"/>이다.
                        로그의 합에서 비 <InlineMath math="q(x^k \mid x^0)/q(x^{k-1} \mid x^0)"/>는 차례로 지워져{" "}
                        <InlineMath math="q(x^K \mid x^0)/q(x^1 \mid x^0)"/>만 남는다. <InlineMath math="q(x^1 \mid x^0)"/>는{" "}
                        <InlineMath math="k = 1"/>인 항과 지워진다. 남는 것은 다음과 같다.
                    </p>}
                />
                <BlockMath math="\begin{gathered} \underbrace{D_{\mathrm{KL}}\big(q(x^K \mid x^0) \,\|\, p(x^K)\big)}_{\text{constant } C} + \sum_{k=2}^{K} \mathbb{E}_q\Big[ D_{\mathrm{KL}}\big(q(x^{k-1} \mid x^k, x^0) \,\|\, p_\theta(x^{k-1} \mid x^k)\big) \Big] \\[4pt] +\; \underbrace{\mathbb{E}_q\big[-\log p_\theta(x^0 \mid x^1)\big]}_{L_1} \end{gathered}"/>
                <Terms items={[
                    ["C", t("does not depend on θ; it is small when the last level is almost pure noise", "θ와 무관하다. 마지막 단계가 거의 noise뿐이면 작다")],
                    ["L_1", t("last denoising step", "마지막 denoising step")],
                    ["q(x^{k-1} \\mid x^k, x^0)", t("posterior computed above", "위에서 구한 posterior")],
                    ["p_\\theta(x^{k-1} \\mid x^k)", t("learned reverse step", "학습하는 reverse step")],
                    ["D_{\\mathrm{KL}}", "KL divergence"],
                ]}/>
                <T
                    en={<p>
                        This is the first inequality of the next proof. <InlineMath math="\blacksquare"/>
                    </p>}
                    ko={<p>
                        이것이 다음 증명의 첫 부등식이다. <InlineMath math="\blacksquare"/>
                    </p>}
                />
            </Proof>

            <Proof title={t("Why predicting the noise is maximum likelihood, up to weights", "Noise 예측이 가중치를 빼면 maximum likelihood인 이유")}>
                <T
                    en={<>
                        <p>
                            Assume the forward process above and a reverse model{" "}
                            <InlineMath math="p_\theta(x^{k-1} \mid x^k) = \mathcal{N}(\mu_\theta, \sigma_k^2 I)"/> with{" "}
                            <InlineMath math="\sigma_k"/> fixed. The observation conditions every term and is left out.
                        </p>
                        <p><strong>Step 1.</strong> Jensen's inequality bounds the negative log-likelihood by a sum over the
                            levels:</p>
                        <BlockMath math={String.raw`-\log p_\theta(x^0) \le \sum_{k=2}^{K} \mathbb{E}_q\Big[D_{\mathrm{KL}}\big(q(x^{k-1} \mid x^k, x^0) \,\|\, p_\theta(x^{k-1} \mid x^k)\big)\Big] + L_1 + C`}/>
                        <Terms items={[
                            ["p_\\theta", "model that runs from noise to data"],
                            ["q", "forward process, without parameters"],
                            ["L_1", "reconstruction term of the last denoising step"],
                            ["C", "term of level K, independent of θ"],
                        ]}/>
                        <p>
                            <strong>Step 2.</strong> By Bayes' rule, <InlineMath math="q(x^{k-1} \mid x^k, x^0)"/> is a product of
                            Gaussians and hence Gaussian. Completing the square gives the variance{" "}
                            <InlineMath math="\sigma_k^2"/> from the sampling formula and the mean
                        </p>
                        <BlockMath math={String.raw`\tilde\mu_k = \frac{\sqrt{\bar\alpha_{k-1}}(1 - \alpha_k)\, x^0 + \sqrt{\alpha_k}(1 - \bar\alpha_{k-1})\, x^k}{1 - \bar\alpha_k} = \frac{1}{\sqrt{\alpha_k}}\left( x^k - \frac{1 - \alpha_k}{\sqrt{1 - \bar\alpha_k}}\, \varepsilon \right)`}/>
                        <Terms items={[
                            ["\\tilde\\mu_k", "mean of the true reverse step when the clean action sequence is known"],
                            ["\\varepsilon", "noise in xᵏ; the second form replaces x⁰ by (xᵏ − √(1−ᾱₖ) ε) / √ᾱₖ"],
                            ["\\alpha_k, \\bar\\alpha_k", "noise schedule"],
                            ["x^0, x^k", "clean and noisy action sequence"],
                        ]}/>
                        <p><strong>Step 3.</strong> Give <InlineMath math="\mu_\theta"/> the same form with{" "}
                            <InlineMath math="\varepsilon_\theta"/> in place of <InlineMath math="\varepsilon"/>. The divergence of two
                            Gaussians with equal variance is a squared distance:</p>
                        <BlockMath math={KL}/>
                        <Terms items={[
                            ["\\tilde\\mu_k, \\mu_\\theta", "true and modelled mean of the reverse step"],
                            ["\\sigma_k", "standard deviation of the reverse step"],
                            ["\\varepsilon, \\varepsilon_\\theta", "true and predicted noise"],
                            ["\\alpha_k, \\bar\\alpha_k", "noise schedule"],
                        ]}/>
                        <p>
                            <strong>Step 4.</strong> Dropping the factor in front gives the loss used in training. All levels still
                            have the same minimizer if the network can represent it, but the loss is no longer exactly the bound. Ho et
                            al. chose it since it produced better samples. <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                    ko={<>
                        <p>
                            위의 forward process와 reverse 모델{" "}
                            <InlineMath math="p_\theta(x^{k-1} \mid x^k) = \mathcal{N}(\mu_\theta, \sigma_k^2 I)"/>를 가정한다.{" "}
                            <InlineMath math="\sigma_k"/>는 고정한다. Observation은 모든 항에 조건으로 들어가므로 적지 않는다.
                        </p>
                        <p><strong>1단계.</strong> Jensen 부등식을 쓰면 negative log-likelihood를 level별 합으로 묶을 수 있다.</p>
                        <BlockMath math={String.raw`-\log p_\theta(x^0) \le \sum_{k=2}^{K} \mathbb{E}_q\Big[D_{\mathrm{KL}}\big(q(x^{k-1} \mid x^k, x^0) \,\|\, p_\theta(x^{k-1} \mid x^k)\big)\Big] + L_1 + C`}/>
                        <Terms items={[
                            ["p_\\theta", "noise에서 데이터를 만들어 내는 모델"],
                            ["q", "forward process. 파라미터가 없다"],
                            ["L_1", "마지막 denoising 단계의 복원 항"],
                            ["C", "K단계의 항. θ와 무관하다"],
                        ]}/>
                        <p>
                            <strong>2단계.</strong> Bayes 정리로 쓰면 <InlineMath math="q(x^{k-1} \mid x^k, x^0)"/>는 Gaussian의 곱이므로 역시
                            Gaussian이다. 완전제곱으로 정리하면 분산은 앞에서 쓴 <InlineMath math="\sigma_k^2"/>이고 평균은 다음과 같다.
                        </p>
                        <BlockMath math={String.raw`\tilde\mu_k = \frac{\sqrt{\bar\alpha_{k-1}}(1 - \alpha_k)\, x^0 + \sqrt{\alpha_k}(1 - \bar\alpha_{k-1})\, x^k}{1 - \bar\alpha_k} = \frac{1}{\sqrt{\alpha_k}}\left( x^k - \frac{1 - \alpha_k}{\sqrt{1 - \bar\alpha_k}}\, \varepsilon \right)`}/>
                        <Terms items={[
                            ["\\tilde\\mu_k", "깨끗한 action sequence를 알 때 실제 reverse 단계의 평균"],
                            ["\\varepsilon", "xᵏ에 섞인 noise. 두 번째 꼴은 x⁰에 (xᵏ − √(1−ᾱₖ) ε) / √ᾱₖ를 넣은 것이다"],
                            ["\\alpha_k, \\bar\\alpha_k", "noise schedule"],
                            ["x^0, x^k", "깨끗한 action sequence와 noise가 섞인 action sequence"],
                        ]}/>
                        <p><strong>3단계.</strong> <InlineMath math="\mu_\theta"/>도 같은 꼴로 두고 <InlineMath math="\varepsilon"/> 자리에{" "}
                            <InlineMath math="\varepsilon_\theta"/>를 넣는다. 분산이 같은 두 Gaussian의 KL divergence는 평균 사이의 제곱
                            거리로 정해진다.</p>
                        <BlockMath math={KL}/>
                        <Terms items={[
                            ["\\tilde\\mu_k, \\mu_\\theta", "reverse 단계의 실제 평균과 모델의 평균"],
                            ["\\sigma_k", "reverse 단계의 표준편차"],
                            ["\\varepsilon, \\varepsilon_\\theta", "실제 noise와 예측한 noise"],
                            ["\\alpha_k, \\bar\\alpha_k", "noise schedule"],
                        ]}/>
                        <p>
                            <strong>4단계.</strong> 앞에 곱해진 계수를 빼면 학습에 쓰는 손실이 된다. 신경망이 답을 나타낼 수 있다면 어느 level이든
                            최소가 되는 지점은 그대로지만, 손실이 더는 bound 자체와 같지 않다. Ho et al.은 이쪽이 더 좋은 sample을 만들어서
                            골랐다. <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                />
            </Proof>

            <h2>Demo</h2>
            <T
                en={<>
                    <p>
                        A robot has to get past a pillar and reach the green circle. The 60 demonstrations, drawn faintly, use both sides with equal probability. The upper picture shows 20 evaluation rollouts after each evaluation. The lower one shows
                        12 action sequences for the start position while the noise is removed.
                    </p>
                    <p>
                        The diffusion policy learns to pass on both sides. Set <code>policy</code> to <code>mse</code>: the same network
                        now predicts the action sequence directly, all action sequences coincide, and most rollouts hit the pillar. Some succeed
                        because a small deviation from the center line already selects a side. With the diffusion policy and{" "}
                        <code>execute</code> at 1, the success rate ended lower than with 4 on the seeds we ran.
                    </p>
                </>}
                ko={<>
                    <p>
                        로봇이 기둥을 지나 초록색 원까지 가야 한다. 흐리게 그린 demonstration 60개는 1/2의 확률로 고른 쪽으로 지나간다. 위 그림은 평가할
                        때마다 20번씩 달린 evaluation rollout이고, 아래 그림은 출발 위치에서 뽑은 action sequence 12개에서 noise를 걷어 내는 과정이다.
                    </p>
                    <p>
                        Diffusion policy는 양쪽 길을 모두 배운다. <code>policy</code>를 <code>mse</code>로 바꾸면 같은 신경망이 action sequence를 바로
                        예측한다. 그러면 action sequence가 모두 하나로 겹치고 대부분 기둥에 부딪힌다. 일부는 성공하는데, 중심선에서 조금만 벗어나도 한쪽이
                        정해지기 때문이다. Diffusion policy에서 <code>execute</code>를 1로 두면, 직접 돌려 본 seed에서는 4일 때보다 성공률이 낮게
                        끝났다.
                    </p>
                </>}
            />
            <TrainingLab
                slug="diffusion_policy"
                label={t("Two ways around a pillar", "기둥을 피하는 두 가지 길")}
                xLabel={{en: "gradient steps", ko: "gradient step"}}
                controls={[
                    {name: "policy", values: ["diffusion", "mse"]},
                    {name: "execute", values: [1, 4, 8]},
                    {name: "levels", values: [5, 20]},
                ]}
                charts={[
                    {
                        title: {en: "Success rate over 20 rollouts", ko: "rollout 20번의 성공률"}, yRange: [0, 1.05],
                        series: [{metric: "success", label: {en: "success", ko: "성공률"}}],
                    },
                    {
                        title: {en: "Successful rollouts that pass above", ko: "성공한 rollout 중 위로 지나간 비율"}, yRange: [0, 1.05],
                        series: [{metric: "above", label: {en: "share above", ko: "위쪽 비율"}}],
                        marks: [{y: 0.5, label: {en: "expected in the demonstrations", ko: "demonstration에서 기대되는 비율"}}],
                    },
                ]}
                scene={(props) => <DenoisingScene {...props}/>}
            />

            <h2>Implementation</h2>
            <Source section="offline" slug="diffusion_policy" python={python} typescript={typescript}/>

            <h2>References</h2>
            <ul>
                <li>
                    C. Chi et al.,{" "}
                    <a href="https://arxiv.org/abs/2303.04137" target="_blank" rel="noopener noreferrer">
                        <em>Diffusion Policy: Visuomotor Policy Learning via Action Diffusion</em></a>, RSS 2023.
                </li>
                <li>
                    J. Ho, A. Jain, P. Abbeel,{" "}
                    <a href="https://arxiv.org/abs/2006.11239" target="_blank" rel="noopener noreferrer">
                        <em>Denoising Diffusion Probabilistic Models</em></a>, NeurIPS 2020.
                </li>
                <li>
                    A. Nichol, P. Dhariwal,{" "}
                    <a href="https://arxiv.org/abs/2102.09672" target="_blank" rel="noopener noreferrer">
                        <em>Improved Denoising Diffusion Probabilistic Models</em></a>, ICML 2021.
                </li>
                <li>
                    J. Song, C. Meng, S. Ermon,{" "}
                    <a href="https://arxiv.org/abs/2010.02502" target="_blank" rel="noopener noreferrer">
                        <em>Denoising Diffusion Implicit Models</em></a>, ICLR 2021.
                </li>
            </ul>
        </>
    )
}

export default DiffusionPolicyPage
