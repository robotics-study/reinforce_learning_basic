import {T, useTr} from "../../libs/i18n";
import {BlockMath, InlineMath} from "../../components/math/Tex";
import Terms from "../../components/math/Terms";
import Proof from "../../components/Proof";
import Pseudocode from "../../components/Pseudocode";
import Source from "../../components/Source";
import TrainingLab from "../../components/lab/TrainingLab";
import {
    BairdScene, GeneralizationFigure, MountainCarScene, ProjectionFigure,
} from "../../components/lab/scenes_value_based";
import python from "../../../../python/rl/value_based/function_approximation.py?raw";
import typescript from "../../libs/rl/algorithms/value_based/function_approximation.ts?raw";

const PSEUDOCODE = `w = 0
for each episode:
    s = start;  a = epsilon-greedy action for q(s, .) = w[., active(s)].sum()
    until the episode ends:
        s', r, terminated = environment(s, a)
        if terminated:  target = r                                      # 1
        else:           a' = epsilon-greedy action in s'                # 2
                        target = r + gamma * q(s', a')
        delta = target - q(s, a)                                        # 3
        for each tile i in active(s):  w[a, i] += alpha / tilings * delta   # 4
        s, a = s', a'`

const FunctionApproximationPage = () => {
    const t = useTr()
    return (
        <>
            <T
                en={<p>
                    A robot arm with six joints has a continuous state, so a table with one entry per state cannot even be
                    written down. Function approximation stores a weight vector instead and computes the value from features of
                    the state. An update for one state then changes the values of other states too. That makes learning from
                    limited experience possible, and it also breaks the convergence proofs of the tabular methods. This page
                    treats the linear case, where both effects can be calculated.
                </p>}
                ko={<p>
                    관절이 여섯 개인 로봇 팔의 상태는 연속이다. 상태마다 한 칸씩 두는 표는 만들 수조차 없다. Function approximation은 표 대신 가중치
                    벡터를 저장하고, 상태의 feature로 value를 계산한다. 그러면 상태 하나를 고칠 때 다른 상태의 value도 함께 바뀐다. 적은
                    경험으로 배울 수 있는 것은 이 덕분이지만, tabular 방법의 수렴 증명은 더 이상 통하지 않는다. 이 페이지는 두 효과를
                    모두 계산해 볼 수 있는 선형 근사를 다룬다.
                </p>}
            />

            <h2>{t("Linear Features and Tile Coding", "Linear feature와 tile coding")}</h2>
            <T
                en={<>
                    <p>
                        Describe each state by a fixed feature vector and let the value be a weighted sum of the features:
                    </p>
                    <BlockMath math="\hat v(s, w) = w^\top x(s) = \sum_{i=1}^{d} w_i\, x_i(s), \qquad \nabla_w \hat v(s, w) = x(s)"/>
                    <Terms items={[
                        ["\\hat v(s, w)", "approximate value of state s"],
                        ["x(s)", <><strong>new term</strong>: feature vector of s, chosen in advance and not learned</>],
                        ["w", <><strong>new term</strong>: weight vector, the only thing that is learned</>],
                        ["d", "number of features, much smaller than the number of states"],
                        ["\\nabla_w", "gradient with respect to the weights"],
                    ]}/>
                    <p>
                        A table is the special case with one indicator feature per state. <strong>Tile coding</strong> (the CMAC of
                        Albus, 1975) uses indicators of regions. One grid over the state space, a <em>tiling</em>, has one active
                        tile for each state. Several tilings with shifted origins overlap, so nearby states share most of their
                        active tiles and distant states share none. The width of a tile sets how far an update reaches, and the
                        number of tilings sets how finely two states can be told apart. A <strong>radial basis function</strong>{" "}
                        replaces the hard edge of a tile with a Gaussian{" "}
                        <InlineMath math="x_i(s) = \exp(-\lVert s - c_i \rVert^2 / 2\sigma^2)"/> around a center{" "}
                        <InlineMath math="c_i"/>. The result is smooth, but every feature is then nonzero and has to be computed.
                    </p>
                </>}
                ko={<>
                    <p>
                        상태마다 정해진 feature vector를 두고, value를 feature의 가중합으로 나타낸다.
                    </p>
                    <BlockMath math="\hat v(s, w) = w^\top x(s) = \sum_{i=1}^{d} w_i\, x_i(s), \qquad \nabla_w \hat v(s, w) = x(s)"/>
                    <Terms items={[
                        ["\\hat v(s, w)", "상태 s의 추정 value"],
                        ["x(s)", <><strong>새로 추가된 항</strong>. s의 feature vector. 미리 정하고 학습하지 않는다</>],
                        ["w", <><strong>새로 추가된 항</strong>. 가중치 벡터. 학습하는 것은 이것뿐이다</>],
                        ["d", "feature의 개수. 상태의 개수보다 훨씬 작다"],
                        ["\\nabla_w", "가중치에 대한 기울기"],
                    ]}/>
                    <p>
                        상태마다 indicator function을 하나씩 feature로 쓰면 표와 같아진다. <strong>Tile coding</strong>(Albus, 1975의 CMAC)은
                        영역의 indicator function을 쓴다. 상태 공간에 grid를 하나 씌운 것을 <em>tiling</em>이라 하고, 상태마다 tile 하나가 켜진다.
                        원점을 조금씩 옮긴 tiling 여러 개를 겹치면 가까운 상태끼리는 켜진 tile을 대부분 공유하고 먼 상태끼리는 전혀 공유하지
                        않는다. 갱신이 미치는 거리는 tile의 폭이 정하고, 두 상태를 얼마나 세밀하게 구별하는지는 tiling의 개수가 정한다.{" "}
                        <strong>RBF</strong>(radial basis function)는 tile의 딱딱한 경계 대신 중심 <InlineMath math="c_i"/> 둘레의
                        Gaussian 함수 <InlineMath math="x_i(s) = \exp(-\lVert s - c_i \rVert^2 / 2\sigma^2)"/>을 쓴다. 근사가
                        매끄러워지지만 모든 feature가 0이 아니어서 전부 계산해야 한다.
                    </p>
                </>}
            />
            <GeneralizationFigure/>

            <h2>{t("Semi-Gradient TD", "Semi-gradient TD")}</h2>
            <T
                en={<>
                    <p>
                        With fewer weights than states, no choice of <InlineMath math="w"/> is right everywhere. We have to say
                        which states matter, and the usual answer is a weighting by how often they are visited:
                    </p>
                    <BlockMath math="\overline{VE}(w) = \lVert \hat v_w - v_\pi \rVert_\mu^2 = \sum_s \mu(s)\,\big[\hat v(s, w) - v_\pi(s)\big]^2"/>
                    <Terms items={[
                        ["\\overline{VE}", "mean squared value error"],
                        ["\\hat v_w", "vector of approximate values of all states"],
                        ["v_\\pi", "true value of the policy pi"],
                        ["\\mu(s)", <><strong>new term</strong>: share of time spent in s, with sum 1</>],
                    ]}/>
                    <p>
                        Stochastic gradient descent on this error moves <InlineMath math="w"/> by{" "}
                        <InlineMath math="\alpha [v_\pi(s) - \hat v(s, w)]\, x(s)"/>. We do not know{" "}
                        <InlineMath math="v_\pi(s)"/>. Monte Carlo replaces it with the return, which is unbiased, so the method
                        remains gradient descent. TD replaces it with a bootstrapped target:
                    </p>
                    <BlockMath math="w \leftarrow w + \alpha\,\big[\,r + \gamma\, w^\top x(s') - w^\top x(s)\,\big]\, x(s)"/>
                    <Terms items={[
                        ["\\alpha", "step size"],
                        ["r, s'", "observed reward and next state"],
                        ["\\gamma", "discount factor"],
                        ["w^\\top x(s')", "bootstrap value, 0 if s' is terminal"],
                        ["x(s)", "gradient of the prediction, so only active features change"],
                    ]}/>
                    <p>
                        The target depends on <InlineMath math="w"/> as well, but the update ignores that part of the derivative.
                        This is why it is called a <strong>semi-gradient</strong> method. For control, use one weight vector per
                        action, replace <InlineMath math="\hat v"/> by <InlineMath math="\hat q(s, a, w)"/>, and take the
                        target of Sarsa.
                    </p>
                </>}
                ko={<>
                    <p>
                        가중치가 상태보다 적으면 어떤 <InlineMath math="w"/>도 모든 상태에서 맞을 수 없다. 어느 상태가 중요한지 정해야
                        하고, 보통은 방문하는 빈도로 가중한다.
                    </p>
                    <BlockMath math="\overline{VE}(w) = \lVert \hat v_w - v_\pi \rVert_\mu^2 = \sum_s \mu(s)\,\big[\hat v(s, w) - v_\pi(s)\big]^2"/>
                    <Terms items={[
                        ["\\overline{VE}", "value의 평균 제곱 오차"],
                        ["\\hat v_w", "모든 상태의 추정 value를 모은 벡터"],
                        ["v_\\pi", "정책 pi의 true value"],
                        ["\\mu(s)", <><strong>새로 추가된 항</strong>. s에 머무는 시간의 비율. 모두 더하면 1이다</>],
                    ]}/>
                    <p>
                        이 오차에 stochastic gradient descent를 쓰면 <InlineMath math="w"/>는{" "}
                        <InlineMath math="\alpha [v_\pi(s) - \hat v(s, w)]\, x(s)"/>만큼 움직인다. 그런데{" "}
                        <InlineMath math="v_\pi(s)"/>는 모르는 값이다. Monte Carlo는 그 자리에 return을 넣는다. Return은 편향이 없으므로
                        여전히 gradient descent다. TD는 bootstrap한 target을 넣는다.
                    </p>
                    <BlockMath math="w \leftarrow w + \alpha\,\big[\,r + \gamma\, w^\top x(s') - w^\top x(s)\,\big]\, x(s)"/>
                    <Terms items={[
                        ["\\alpha", "step size"],
                        ["r, s'", "관측한 보상과 다음 상태"],
                        ["\\gamma", "discount factor"],
                        ["w^\\top x(s')", "bootstrap 값. s'이 terminal state면 0이다"],
                        ["x(s)", "예측값의 기울기. 켜진 feature의 가중치만 바뀐다"],
                    ]}/>
                    <p>
                        Target도 <InlineMath math="w"/>에 의존하지만 갱신식은 그 부분의 미분을 무시한다. 그래서{" "}
                        <strong>semi-gradient</strong> 방법이라고 부른다. 제어에서는 행동마다 가중치 벡터를 따로 두고{" "}
                        <InlineMath math="\hat v"/>를 <InlineMath math="\hat q(s, a, w)"/>로 바꾼 뒤 Sarsa의 target을 쓴다.
                    </p>
                </>}
            />

            <h2>{t("Projected Bellman Error and the TD Fixed Point", "Projected Bellman error와 TD fixed point")}</h2>
            <T
                en={<>
                    <p>
                        If semi-gradient TD does not descend a value error, where does it stop? Average the update over{" "}
                        <InlineMath math="s \sim \mu"/> and its successor. The mean step is linear in <InlineMath math="w"/>:
                    </p>
                    <BlockMath math="\begin{gathered} \mathbb{E}[\Delta w] = \alpha\,(b - A w) \\[4pt] A = \mathbb{E}\big[x(S)\,(x(S) - \gamma\, x(S'))^\top\big] = X^\top D\,(I - \gamma P)\,X, \quad b = \mathbb{E}[R\,x(S)] \end{gathered}"/>
                    <Terms items={[
                        ["\\Delta w", "change of the weights in one update"],
                        ["\\alpha", "step size"],
                        ["A, b", <><strong>new terms</strong>: a d x d matrix and a vector that summarize the features and the environment</>],
                        ["X", "feature matrix, one row x(s) per state"],
                        ["D", "diagonal matrix of the state weights mu(s)"],
                        ["P", "transition matrix of the policy"],
                        ["S, R, S'", "random state, reward and next state"],
                        ["\\gamma, I", "discount factor and identity matrix"],
                    ]}/>
                    <p>
                        The mean step is zero at <InlineMath math="w_{TD} = A^{-1} b"/>, the <strong>TD fixed point</strong>. It
                        has a geometric meaning. The Bellman operator <InlineMath math="T"/> usually maps a representable value
                        function to one that is not representable. The projection <InlineMath math="\Pi"/> returns the closest
                        representable one. The TD fixed point is where both together change nothing, and the distance from that
                        condition is the projected Bellman error:
                    </p>
                    <BlockMath math="\overline{PBE}(w) = \lVert \Pi\,(T \hat v_w - \hat v_w) \rVert_\mu^2, \qquad \overline{PBE}(w_{TD}) = 0"/>
                    <Terms items={[
                        ["\\overline{PBE}", <><strong>new term</strong>: mean squared projected Bellman error</>],
                        ["T \\hat v_w", "expected reward plus discounted value of the next state, for the policy pi"],
                        ["\\Pi", "projection onto the span of the features, closest in the norm weighted by mu"],
                        ["\\hat v_w", "vector of approximate values"],
                        ["w_{TD}", "TD fixed point"],
                    ]}/>
                </>}
                ko={<>
                    <p>
                        Semi-gradient TD가 value error를 줄이는 것이 아니라면 어디에서 멈출까? 갱신을 <InlineMath math="s \sim \mu"/>와
                        그다음 상태에 대해 평균하면, 평균 이동량은 <InlineMath math="w"/>의 일차식이다.
                    </p>
                    <BlockMath math="\begin{gathered} \mathbb{E}[\Delta w] = \alpha\,(b - A w) \\[4pt] A = \mathbb{E}\big[x(S)\,(x(S) - \gamma\, x(S'))^\top\big] = X^\top D\,(I - \gamma P)\,X, \quad b = \mathbb{E}[R\,x(S)] \end{gathered}"/>
                    <Terms items={[
                        ["\\Delta w", "갱신 한 번에 가중치가 바뀌는 양"],
                        ["\\alpha", "step size"],
                        ["A, b", <><strong>새로 추가된 항</strong>. feature와 환경을 요약하는 d x d 행렬과 벡터</>],
                        ["X", "feature matrix. 상태마다 x(s)가 한 행이다"],
                        ["D", "상태의 가중치 mu(s)를 대각선에 놓은 행렬"],
                        ["P", "정책의 transition matrix"],
                        ["S, R, S'", "상태, 보상, 다음 상태(확률변수)"],
                        ["\\gamma, I", "discount factor와 identity matrix"],
                    ]}/>
                    <p>
                        평균 이동량이 0이 되는 <InlineMath math="w_{TD} = A^{-1} b"/>를 <strong>TD fixed point</strong>라고 한다. 기하적인
                        뜻도 있다. Bellman operator <InlineMath math="T"/>를 적용하면 대개 feature로 나타낼 수 없는 함수가 된다. Projection{" "}
                        <InlineMath math="\Pi"/>는 나타낼 수 있는 함수 중 가장 가까운 것을 돌려준다. 이 둘을 차례로 적용해도 바뀌지 않는
                        점이 TD fixed point이고, 그 조건에서 벗어난 정도가 projected Bellman error다.
                    </p>
                    <BlockMath math="\overline{PBE}(w) = \lVert \Pi\,(T \hat v_w - \hat v_w) \rVert_\mu^2, \qquad \overline{PBE}(w_{TD}) = 0"/>
                    <Terms items={[
                        ["\\overline{PBE}", <><strong>새로 추가된 항</strong>. projected Bellman error의 제곱 평균</>],
                        ["T \\hat v_w", "정책 pi에서 기대 보상에 discount한 다음 상태의 value를 더한 것"],
                        ["\\Pi", "feature가 펼치는 공간으로의 projection. mu로 가중한 거리가 가장 가까운 점을 고른다"],
                        ["\\hat v_w", "추정 value 벡터"],
                        ["w_{TD}", "TD fixed point"],
                    ]}/>
                </>}
            />
            <ProjectionFigure/>
            <T
                en={<>
                    <p>
                        Tsitsiklis and Van Roy (1997) proved that on-policy linear TD converges to this point with probability 1.
                        Their assumptions are a fixed policy whose Markov chain is irreducible and aperiodic, updates along the
                        trajectory of that chain so that <InlineMath math="\mu"/> is its stationary distribution, linearly
                        independent features, <InlineMath math="\gamma < 1"/>, and decreasing step sizes with{" "}
                        <InlineMath math="\sum_t \alpha_t = \infty"/> and <InlineMath math="\sum_t \alpha_t^2 < \infty"/>. The
                        limit is not the best fit <InlineMath math="\Pi v_\pi"/>, but its error is bounded:
                    </p>
                    <BlockMath math="\lVert \hat v_{w_{TD}} - v_\pi \rVert_\mu \;\le\; \frac{1}{1 - \gamma}\,\lVert \Pi v_\pi - v_\pi \rVert_\mu"/>
                    <Terms items={[
                        ["\\hat v_{w_{TD}}", "values at the TD fixed point"],
                        ["v_\\pi", "true values"],
                        ["\\Pi v_\\pi", "best representable approximation of the true values"],
                        ["\\lVert \\cdot \\rVert_\\mu", "norm weighted by the on-policy distribution mu"],
                        ["\\gamma", "discount factor, below 1"],
                    ]}/>
                    <p>
                        For <InlineMath math="\gamma = 0.99"/> the factor is 100, so the guarantee is loose. The proof block below
                        derives a sharper factor.
                    </p>
                </>}
                ko={<>
                    <p>
                        Tsitsiklis와 Van Roy(1997)는 on-policy 선형 TD가 확률 1로 이 점에 수렴함을 증명했다. 가정은 다음과 같다. 정책은
                        고정되어 있고 그 Markov chain은 irreducible, aperiodic이다. 그 chain의 trajectory를 따라 갱신하므로{" "}
                        <InlineMath math="\mu"/>는 stationary distribution이다. Feature들은 선형 독립이고 <InlineMath math="\gamma < 1"/>이다. Step size는{" "}
                        <InlineMath math="\sum_t \alpha_t = \infty"/>, <InlineMath math="\sum_t \alpha_t^2 < \infty"/>를 만족하며
                        줄어든다. 수렴하는 곳은 projection <InlineMath math="\Pi v_\pi"/>가 아니지만 오차에는 한계가 있다.
                    </p>
                    <BlockMath math="\lVert \hat v_{w_{TD}} - v_\pi \rVert_\mu \;\le\; \frac{1}{1 - \gamma}\,\lVert \Pi v_\pi - v_\pi \rVert_\mu"/>
                    <Terms items={[
                        ["\\hat v_{w_{TD}}", "TD fixed point에서의 value"],
                        ["v_\\pi", "true value"],
                        ["\\Pi v_\\pi", "feature로 나타낼 수 있는 것 중 true value에 가장 가까운 근사"],
                        ["\\lVert \\cdot \\rVert_\\mu", "on-policy 분포 mu로 가중한 norm"],
                        ["\\gamma", "discount factor. 1보다 작다"],
                    ]}/>
                    <p>
                        <InlineMath math="\gamma = 0.99"/>이면 계수가 100이므로 느슨한 보장이다. 아래 증명에서 더 작은 계수를 유도한다.
                    </p>
                </>}
            />

            <h2>{t("The Deadly Triad and Baird's Counterexample", "Deadly triad와 Baird의 반례")}</h2>
            <T
                en={<>
                    <p>
                        The convergence result needs <InlineMath math="\mu"/> to be the distribution of the policy being
                        evaluated. Off-policy data have a different one, and the matrix <InlineMath math="A"/> may then have an
                        eigenvalue with negative real part. In that direction the mean update pushes away from the fixed point,
                        whatever the step size. Divergence can occur when three things come together: function approximation,
                        bootstrapping, and off-policy training. Sutton and Barto call this the <strong>deadly triad</strong>.
                    </p>
                    <p>
                        Baird (1995) built a small example. The version here is the one in Sutton and Barto (example 11.2), with
                        seven states and eight weights. The upper states have value{" "}
                        <InlineMath math="2 w_i + w_8"/>, the lower state <InlineMath math="w_7 + 2 w_8"/>. The behaviour policy
                        moves to a random upper state with probability 6/7 and to the lower state with probability 1/7. The target
                        policy always moves to the lower state. Every reward is 0, so <InlineMath math="w = 0"/> is an exact
                        solution. TD with importance sampling still diverges, because the features can represent the answer but
                        the update does not lead there:
                    </p>
                    <BlockMath math="w \leftarrow w + \alpha\,\rho\,\big[\,r + \gamma\, w^\top x(s') - w^\top x(s)\,\big]\, x(s), \qquad \rho = \frac{\pi(a \mid s)}{b(a \mid s)}"/>
                    <Terms items={[
                        ["\\rho", "importance sampling ratio: 7 when the action leads to the lower state, otherwise 0"],
                        ["\\pi, b", "target policy and behaviour policy"],
                        ["w, x", "weights and feature vector"],
                        ["r, s'", "reward (always 0 here) and next state"],
                        ["\\alpha, \\gamma", "step size and discount factor"],
                    ]}/>
                    <p>
                        The ratio corrects the action but not the state distribution. Upper states are updated as often as the
                        behaviour policy visits them. Each of those updates raises the shared weight{" "}
                        <InlineMath math="w_8"/>, which counts twice in the lower state, so the target moves up faster than the
                        prediction.
                    </p>
                    <p>
                        <strong>Gradient-TD</strong> methods descend the projected Bellman error itself. TDC (Sutton et al., 2009)
                        keeps a second weight vector that estimates the TD error and adds a correction term:
                    </p>
                    <BlockMath math="\begin{gathered} w \leftarrow w + \alpha\,\rho\,\big[\,\delta\, x(s) - \gamma\, x(s')\, (x(s)^\top h)\,\big] \\[4pt] h \leftarrow h + \beta\,\rho\,\big[\,\delta - x(s)^\top h\,\big]\, x(s) \end{gathered}"/>
                    <Terms items={[
                        ["\\delta", "TD error r + gamma w'x(s') - w'x(s)"],
                        ["h", <><strong>new term</strong>: second weight vector, a linear prediction of the TD error</>],
                        ["\\gamma\\, x(s')(x(s)^\\top h)", <><strong>new term</strong>: gradient correction that plain TD leaves out</>],
                        ["\\alpha, \\beta", "step sizes of the two weight vectors"],
                        ["\\rho", "importance sampling ratio"],
                    ]}/>
                </>}
                ko={<>
                    <p>
                        위의 수렴 결과에서 <InlineMath math="\mu"/>는 평가하는 정책 자신의 분포여야 한다. Off-policy 데이터의 분포는 이와
                        다르다. 그러면 행렬 <InlineMath math="A"/>에 실수부가 음수인 eigenvalue가 생길 수 있다. 그 방향에서는 step size와 상관없이
                        평균 갱신이 fixed point에서 멀어진다. Function approximation, bootstrap, off-policy 학습이 함께 있을 때 이런 발산이 생길 수 있고,
                        Sutton과 Barto는 이 조합을 <strong>deadly triad</strong>라고 부른다.
                    </p>
                    <p>
                        Baird(1995)는 작은 예제로 이를 보였다. 여기서는 Sutton과 Barto의 예제 11.2에 나오는 형태를 쓴다. 상태가 일곱 개,
                        가중치가 여덟 개다. 위쪽 상태의 value는 <InlineMath math="2 w_i + w_8"/>, 아래쪽 상태의 value는{" "}
                        <InlineMath math="w_7 + 2 w_8"/>이다. Behaviour policy는 6/7의 확률로 위쪽 상태 중 하나로, 1/7의 확률로 아래쪽
                        상태로 간다. Target policy는 언제나 아래쪽 상태로 간다. 보상이 모두 0이므로 <InlineMath math="w = 0"/>이 정확한
                        해다. Feature로 답을 나타낼 수 있는데도 importance sampling을 쓴 TD는 발산한다.
                    </p>
                    <BlockMath math="w \leftarrow w + \alpha\,\rho\,\big[\,r + \gamma\, w^\top x(s') - w^\top x(s)\,\big]\, x(s), \qquad \rho = \frac{\pi(a \mid s)}{b(a \mid s)}"/>
                    <Terms items={[
                        ["\\rho", "importance sampling ratio. 아래쪽 상태로 가는 행동이면 7, 아니면 0이다"],
                        ["\\pi, b", "target policy와 behaviour policy"],
                        ["w, x", "가중치와 feature vector"],
                        ["r, s'", "보상(여기서는 항상 0)과 다음 상태"],
                        ["\\alpha, \\gamma", "step size와 discount factor"],
                    ]}/>
                    <p>
                        이 비율은 행동의 차이를 보정하지만 상태 분포의 차이는 보정하지 않는다. 위쪽 상태는 behaviour policy가 방문하는 만큼
                        갱신된다. 그때마다 공유하는 가중치 <InlineMath math="w_8"/>이 커지는데, 아래쪽 상태에는 이 가중치가 두 배로
                        들어간다. 그래서 target이 예측값보다 빨리 올라간다.
                    </p>
                    <p>
                        <strong>Gradient-TD</strong> 방법은 projected Bellman error 자체를 내려간다. TDC(Sutton et al., 2009)는 TD error를
                        추정하는 두 번째 가중치 벡터를 두고 보정항을 더한다.
                    </p>
                    <BlockMath math="\begin{gathered} w \leftarrow w + \alpha\,\rho\,\big[\,\delta\, x(s) - \gamma\, x(s')\, (x(s)^\top h)\,\big] \\[4pt] h \leftarrow h + \beta\,\rho\,\big[\,\delta - x(s)^\top h\,\big]\, x(s) \end{gathered}"/>
                    <Terms items={[
                        ["\\delta", "TD error r + gamma w'x(s') - w'x(s)"],
                        ["h", <><strong>새로 추가된 항</strong>. TD error를 선형으로 예측하는 두 번째 가중치 벡터</>],
                        ["\\gamma\\, x(s')(x(s)^\\top h)", <><strong>새로 추가된 항</strong>. 보통의 TD가 빠뜨리는 기울기 보정</>],
                        ["\\alpha, \\beta", "두 가중치 벡터의 step size"],
                        ["\\rho", "importance sampling ratio"],
                    ]}/>
                </>}
            />

            <h2>{t("Properties and Complexity", "성질과 복잡도")}</h2>
            <T
                en={<ul>
                    <li><strong>On-policy evaluation converges</strong> with linear features under the assumptions above. With a
                        constant step size, as in the demo, the weights keep fluctuating around the fixed point.</li>
                    <li><strong>Control has no such guarantee.</strong> In Sarsa the policy changes with the weights, and so does{" "}
                        <InlineMath math="\mu"/>. It works well on mountain car, but the theorem does not cover it.</li>
                    <li><strong>Off-policy TD can diverge</strong>, even for evaluation with linear features. Nonlinear
                        approximators can diverge on-policy as well (Tsitsiklis &amp; Van Roy, 1997).</li>
                    <li><strong>Cost per step</strong>: <InlineMath math="O(k)"/> for each action with <InlineMath math="k"/>{" "}
                        tilings, independent of the number of tiles. Memory grows as{" "}
                        <InlineMath math="k\, m^{\dim s}"/> for <InlineMath math="m"/> tiles per dimension, which limits grids to a
                        few state variables.</li>
                </ul>}
                ko={<ul>
                    <li><strong>On-policy 평가는 수렴한다.</strong> Linear feature를 쓰고 위의 가정이 성립할 때 그렇다. 데모처럼 step size가
                        상수이면 가중치가 fixed point 둘레에서 계속 흔들린다.</li>
                    <li><strong>제어에는 이런 보장이 없다.</strong> Sarsa에서는 가중치가 바뀌면 정책도 바뀌고 <InlineMath math="\mu"/>도
                        바뀐다. Mountain car에서는 잘 되지만 정리가 보장하는 결과는 아니다.</li>
                    <li><strong>Off-policy TD는 발산할 수 있다.</strong> Linear feature로 정책을 평가할 때도 그렇다. 비선형 근사는 on-policy에서도
                        발산할 수 있다(Tsitsiklis &amp; Van Roy, 1997).</li>
                    <li><strong>스텝마다 드는 비용</strong>은 tiling이 <InlineMath math="k"/>개일 때 행동마다{" "}
                        <InlineMath math="O(k)"/>이고 tile의 개수와는 상관없다. 메모리는 차원마다 tile이{" "}
                        <InlineMath math="m"/>개일 때 <InlineMath math="k\, m^{\dim s}"/>로 늘어난다. 그래서 grid는 상태 변수가 몇 개 안 될
                        때만 쓸 수 있다.</li>
                </ul>}
            />

            <h2>{t("The Algorithm", "알고리즘")}</h2>
            <T
                en={<p>
                    Episodic semi-gradient Sarsa with tile coding. <code>active(s)</code> returns one tile index per tiling, so no
                    feature vector is ever built.
                </p>}
                ko={<p>
                    Tile coding을 쓰는 episode 단위의 semi-gradient Sarsa다. <code>active(s)</code>가 tiling마다 tile 번호를 하나씩
                    돌려주므로 feature vector를 실제로 만들 필요가 없다.
                </p>}
            />
            <Pseudocode code={PSEUDOCODE}/>
            <T
                en={<ol>
                    <li>A terminal state has value 0. Do not evaluate the features there, since the weights of nearby tiles would
                        leak into the target.</li>
                    <li>Choose the next action before the update and really take it. That keeps the method on-policy.</li>
                    <li>Compute the TD error once, before changing any weight.</li>
                    <li>Each active feature has gradient 1. Dividing the step size by the number of tilings makes{" "}
                        <InlineMath math="\alpha = 1"/> mean that the prediction jumps all the way to the target. Forgetting the
                        division multiplies the step by the number of tilings and usually makes learning unstable.</li>
                </ol>}
                ko={<ol>
                    <li>Terminal state의 value는 0이다. 그 자리에서 feature를 계산하면 안 된다. 근처 tile의 가중치가 target에 섞여 들어간다.</li>
                    <li>갱신하기 전에 다음 행동을 고르고, 실제로 그 행동을 한다. 그래야 on-policy가 유지된다.</li>
                    <li>TD error는 가중치를 바꾸기 전에 한 번만 계산한다.</li>
                    <li>켜진 feature의 기울기는 모두 1이다. Step size를 tiling 개수로 나누면 <InlineMath math="\alpha = 1"/>이 예측값을
                        target까지 한 번에 옮긴다는 뜻이 된다. 나누는 것을 잊으면 step이 tiling 개수만큼 커져 학습이 불안정해지기 쉽다.</li>
                </ol>}
            />

            <Proof title={t("Stability of the on-policy update and the error bound", "On-policy 갱신의 안정성과 오차 한계")}>
                <T
                    en={<>
                        <p>
                            Assume that <InlineMath math="\mu"/> is the stationary distribution of the policy,{" "}
                            <InlineMath math="\mu(s) > 0"/> for all states, the columns of <InlineMath math="X"/> are linearly
                            independent, and <InlineMath math="\gamma < 1"/>.
                        </p>
                        <p><strong>Step 1.</strong> The transition matrix does not increase the weighted norm. By Jensen's
                            inequality and stationarity,</p>
                        <BlockMath math="\lVert P v \rVert_\mu^2 = \sum_s \mu(s) \Big(\sum_{s'} P_{ss'} v_{s'}\Big)^2 \le \sum_{s'} \Big(\sum_s \mu(s) P_{ss'}\Big) v_{s'}^2 = \lVert v \rVert_\mu^2"/>
                        <Terms items={[
                            ["P_{ss'}", "probability of moving from s to s' under the policy"],
                            ["v", "any vector with one entry per state"],
                            ["\\mu(s)", "stationary probability of s, so the inner sum on the right equals mu(s')"],
                            ["\\lVert \\cdot \\rVert_\\mu", "norm weighted by mu"],
                        ]}/>
                        <p><strong>Step 2.</strong> Hence <InlineMath math="A"/> is positive definite. With{" "}
                            <InlineMath math="v = Xw \ne 0"/> and the Cauchy-Schwarz inequality,</p>
                        <BlockMath math="w^\top A w = \lVert v \rVert_\mu^2 - \gamma\,\langle v, P v \rangle_\mu \ge (1 - \gamma)\,\lVert v \rVert_\mu^2 > 0"/>
                        <Terms items={[
                            ["A", "matrix of the mean update"],
                            ["w, v", "weights and the values Xw they represent"],
                            ["\\langle v, u \\rangle_\\mu", "weighted inner product, the sum of mu(s) v(s) u(s)"],
                            ["\\gamma, P", "discount factor and transition matrix"],
                        ]}/>
                        <p>
                            So the mean dynamics <InlineMath math="\dot w = b - A w"/> are stable and{" "}
                            <InlineMath math="w_{TD}"/> is unique. Step 1 fails when <InlineMath math="\mu"/> comes from another
                            policy, and this is where Baird's example breaks the argument. Convergence of the random updates
                            themselves needs the stochastic approximation argument of the paper.
                        </p>
                        <p><strong>Step 3.</strong> <InlineMath math="T"/> contracts by <InlineMath math="\gamma"/> in this norm
                            by step 1. The error <InlineMath math="v_\pi - \Pi v_\pi"/> is orthogonal to the representable
                            functions. By Pythagoras and <InlineMath math="\hat v_{TD} = \Pi T \hat v_{TD}"/>,</p>
                        <BlockMath math="\begin{gathered} \lVert v_\pi - \hat v_{TD} \rVert_\mu^2 = \lVert v_\pi - \Pi v_\pi \rVert_\mu^2 + \lVert \Pi T v_\pi - \Pi T \hat v_{TD} \rVert_\mu^2 \\[4pt] \le \lVert v_\pi - \Pi v_\pi \rVert_\mu^2 + \gamma^2\, \lVert v_\pi - \hat v_{TD} \rVert_\mu^2 \end{gathered}"/>
                        <Terms items={[
                            ["v_\\pi", "true values, which satisfy v = Tv"],
                            ["\\hat v_{TD}", "values at the TD fixed point"],
                            ["\\Pi, T", "projection, which never increases the norm, and Bellman operator"],
                            ["\\gamma", "discount factor"],
                        ]}/>
                        <p>
                            Solving for the left side gives the factor <InlineMath math="1/\sqrt{1 - \gamma^2}"/>. Since{" "}
                            <InlineMath math="1 - \gamma^2 \ge (1 - \gamma)^2"/>, it is never larger than{" "}
                            <InlineMath math="1/(1-\gamma)"/>. For <InlineMath math="\gamma = 0.99"/> it is about 7.1.{" "}
                            <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                    ko={<>
                        <p>
                            <InlineMath math="\mu"/>가 정책의 stationary distribution이고, 모든 상태에서 <InlineMath math="\mu(s) > 0"/>이며,{" "}
                            <InlineMath math="X"/>의 열들이 선형 독립이고, <InlineMath math="\gamma < 1"/>이라고 가정한다.
                        </p>
                        <p><strong>1단계.</strong> Transition matrix는 가중 norm을 키우지 않는다. Jensen 부등식과 stationary distribution의 성질을 쓰면
                            다음과 같다.</p>
                        <BlockMath math="\lVert P v \rVert_\mu^2 = \sum_s \mu(s) \Big(\sum_{s'} P_{ss'} v_{s'}\Big)^2 \le \sum_{s'} \Big(\sum_s \mu(s) P_{ss'}\Big) v_{s'}^2 = \lVert v \rVert_\mu^2"/>
                        <Terms items={[
                            ["P_{ss'}", "정책을 따를 때 s에서 s'으로 갈 확률"],
                            ["v", "상태마다 원소가 하나씩 있는 임의의 벡터"],
                            ["\\mu(s)", "s의 stationary probability. 그래서 오른쪽 안의 합은 mu(s')과 같다"],
                            ["\\lVert \\cdot \\rVert_\\mu", "mu로 가중한 norm"],
                        ]}/>
                        <p><strong>2단계.</strong> 따라서 <InlineMath math="A"/>는 positive definite다.{" "}
                            <InlineMath math="v = Xw \ne 0"/>이라 두고 Cauchy-Schwarz 부등식을 쓴다.</p>
                        <BlockMath math="w^\top A w = \lVert v \rVert_\mu^2 - \gamma\,\langle v, P v \rangle_\mu \ge (1 - \gamma)\,\lVert v \rVert_\mu^2 > 0"/>
                        <Terms items={[
                            ["A", "평균 갱신을 나타내는 행렬"],
                            ["w, v", "가중치와 그 가중치가 나타내는 value Xw"],
                            ["\\langle v, u \\rangle_\\mu", "가중 내적. mu(s) v(s) u(s)의 합"],
                            ["\\gamma, P", "discount factor와 transition matrix"],
                        ]}/>
                        <p>
                            그러므로 mean dynamics <InlineMath math="\dot w = b - A w"/>는 안정적이고 <InlineMath math="w_{TD}"/>는
                            하나뿐이다. <InlineMath math="\mu"/>가 다른 정책의 분포이면 1단계가 성립하지 않는다. Baird의 반례는 이 자리에서
                            증명을 깨뜨린다. 무작위로 흔들리는 실제 갱신이 수렴한다는 것은 논문의 stochastic approximation 논증이 따로 필요하다.
                        </p>
                        <p><strong>3단계.</strong> 1단계에 따라 <InlineMath math="T"/>는 이 norm에서 거리를{" "}
                            <InlineMath math="\gamma"/>배 이하로 줄인다. 오차 <InlineMath math="v_\pi - \Pi v_\pi"/>는 feature로 나타낼
                            수 있는 함수들과 직교한다. 피타고라스 정리와 <InlineMath math="\hat v_{TD} = \Pi T \hat v_{TD}"/>를 쓴다.</p>
                        <BlockMath math="\begin{gathered} \lVert v_\pi - \hat v_{TD} \rVert_\mu^2 = \lVert v_\pi - \Pi v_\pi \rVert_\mu^2 + \lVert \Pi T v_\pi - \Pi T \hat v_{TD} \rVert_\mu^2 \\[4pt] \le \lVert v_\pi - \Pi v_\pi \rVert_\mu^2 + \gamma^2\, \lVert v_\pi - \hat v_{TD} \rVert_\mu^2 \end{gathered}"/>
                        <Terms items={[
                            ["v_\\pi", "true value. v = Tv를 만족한다"],
                            ["\\hat v_{TD}", "TD fixed point에서의 value"],
                            ["\\Pi, T", "norm을 키우지 않는 projection과 Bellman operator"],
                            ["\\gamma", "discount factor"],
                        ]}/>
                        <p>
                            좌변에 대해 풀면 계수 <InlineMath math="1/\sqrt{1 - \gamma^2}"/>을 얻는다.{" "}
                            <InlineMath math="1 - \gamma^2 \ge (1 - \gamma)^2"/>이므로 이 값은{" "}
                            <InlineMath math="1/(1-\gamma)"/>을 넘지 않는다. <InlineMath math="\gamma = 0.99"/>이면 약 7.1이다.{" "}
                            <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                />
            </Proof>

            <h2>Demo</h2>
            <T
                en={<>
                    <p>
                        <strong>Mountain car.</strong> The engine is too weak to climb the right slope directly, so the car has to
                        back up first. Every step costs 1. The right panel shows the estimated cost to go over position and
                        velocity, with the latest episode drawn on top. The first episodes take several hundred steps. In our runs
                        with five seeds the average over the last 50 of 500 episodes was between 111 and 120 steps. There is no
                        random exploration. The weights start at 0, which is better than any true value, so untried actions look
                        attractive. Set <code>tilings</code> to 1 to see the blocky estimate of a single grid. It ended near 190
                        steps.
                    </p>
                </>}
                ko={<>
                    <p>
                        <strong>Mountain car.</strong> 엔진이 약해서 오른쪽 비탈을 곧장 오르지 못한다. 먼저 뒤로 물러나야 한다. 한 스텝마다
                        비용이 1이다. 오른쪽 그림은 위치와 속도에 따른 cost-to-go의 추정이고, 그 위의 선이 가장 최근 episode다. 처음 몇
                        episode는 수백 스텝이 걸린다. Seed 다섯 개로 돌렸을 때 500 episode 중 마지막 50개의 평균은 111~120스텝이었다.
                        무작위 exploration은 하지 않는다. 가중치의 초깃값 0이 어떤 true value보다도 좋은 값이라서, 해 보지 않은 행동이 좋아 보이기
                        때문이다. <code>tilings</code>를 1로 바꾸면 grid 하나로 만든 계단 모양의 추정이 나온다. 이때는 190스텝 근처에서
                        끝났다.
                    </p>
                </>}
            />
            <TrainingLab
                slug="function_approximation" fps={12}
                label={t("Sarsa with tile coding on mountain car", "tile coding을 쓰는 Sarsa와 mountain car")}
                xLabel={{en: "episode", ko: "episode"}}
                controls={[
                    {name: "tilings", values: [1, 2, 8]},
                    {name: "alpha", values: [0.1, 0.5, 1]},
                    {name: "epsilon", values: [0, 0.1]},
                ]}
                charts={[
                    {
                        title: {en: "Steps per episode", ko: "episode별 스텝 수"}, smooth: 10, yRange: [0, 600],
                        series: [{metric: "steps", label: {en: "steps", ko: "스텝 수"}}],
                    },
                    {
                        title: {en: "Largest estimated cost-to-go", ko: "cost-to-go 추정의 최댓값"},
                        series: [{metric: "max_cost", label: {en: "max cost", ko: "최댓값"}}],
                    },
                ]}
                scene={({frame}) => <MountainCarScene cost={frame.arrays.cost} path={frame.arrays.path}/>}
            />
            <T
                en={<p>
                    <strong>Baird's counterexample.</strong> The correct value of every state is 0, and the chart shows the
                    logarithm of the error. A rising straight line is exponential divergence. Now switch off one leg of the triad.
                    With <code>off_policy</code> or <code>bootstrap</code> off, the error falls to zero. With{" "}
                    <code>approximate</code> off, each state has its own entry and the error stays bounded and shrinks slowly. The
                    same happens with <InlineMath math="\gamma = 0.8"/>, where the mean update is stable. TDC (
                    <code>correction</code>) drops to an error near 2 and then decreases slowly. It also needs a small step size: with{" "}
                    <code>alpha</code> at 0.03 it diverged in our runs. When <code>off_policy</code> is off, only the lower state is
                    visited, so the error is measured there.
                </p>}
                ko={<p>
                    <strong>Baird의 반례.</strong> 모든 상태의 true value가 0이고, 그래프는 오차의 로그를 보여 준다. 직선으로 올라가면 지수적으로
                    발산하는 것이다. 세 조건 중 하나를 끄면 발산이 멈춘다. <code>off_policy</code>나 <code>bootstrap</code>을 끄면 오차가 0으로
                    떨어진다. <code>approximate</code>를 끄면 상태마다 칸이 따로 생겨서 오차가 커지지 않고 천천히 줄어든다.{" "}
                    <InlineMath math="\gamma = 0.8"/>에서도 평균 갱신이 안정적이라 오차가 줄어든다. TDC(<code>correction</code>)는 오차가 2
                    근처까지 떨어진 뒤 아주 느리게 줄어든다. TDC에도 작은 step size가 필요하다. <code>alpha</code>가 0.03이면 우리가 돌린
                    실험에서는 발산했다. <code>off_policy</code>를 끄면 아래쪽 상태만 방문하므로 오차도 그 상태에서만 잰다.
                </p>}
            />
            <TrainingLab
                slug="function_approximation" fps={60}
                overrides={{problem: "baird", alpha: 0.01, gamma: 0.95}}
                label={t("Baird's counterexample", "Baird의 반례")}
                xLabel={{en: "updates", ko: "갱신 횟수"}}
                controls={[
                    {name: "off_policy", values: [true, false]},
                    {name: "bootstrap", values: [true, false]},
                    {name: "approximate", values: [true, false]},
                    {name: "correction", values: [false, true]},
                    {name: "gamma", values: [0.8, 0.95, 0.99]},
                    {name: "alpha", values: [0.01, 0.03]},
                ]}
                charts={[{
                    title: {en: "log10 of the value error", ko: "value error의 log10"},
                    series: [{metric: "log_error", label: {en: "log10 error", ko: "오차의 log10"}}],
                }]}
                scene={({frame}) => <BairdScene values={frame.arrays.values} weights={frame.arrays.weights}/>}
            />

            <h2>Implementation</h2>
            <Source section="value_based" slug="function_approximation" python={python} typescript={typescript}/>

            <h2>References</h2>
            <ul>
                <li>
                    J. N. Tsitsiklis, B. Van Roy,{" "}
                    <a href="https://doi.org/10.1109/9.580874" target="_blank" rel="noopener noreferrer">
                        <em>An Analysis of Temporal-Difference Learning with Function Approximation</em></a>,
                    IEEE Transactions on Automatic Control 42(5), 1997.
                </li>
                <li>
                    L. Baird,{" "}
                    <a href="https://doi.org/10.1016/B978-1-55860-377-6.50013-X" target="_blank" rel="noopener noreferrer">
                        <em>Residual Algorithms: Reinforcement Learning with Function Approximation</em></a>, ICML 1995.
                </li>
                <li>
                    R. S. Sutton, H. R. Maei, D. Precup, S. Bhatnagar, D. Silver, C. Szepesvári, E. Wiewiora,{" "}
                    <a href="https://doi.org/10.1145/1553374.1553501" target="_blank" rel="noopener noreferrer">
                        <em>Fast gradient-descent methods for temporal-difference learning with linear function
                            approximation</em></a>, ICML 2009.
                </li>
                <li>
                    R. S. Sutton,{" "}
                    <a href="https://papers.nips.cc/paper_files/paper/1995/hash/8f1d43620bc6bb580df6e80b0dc05c48-Abstract.html"
                       target="_blank" rel="noopener noreferrer">
                        <em>Generalization in Reinforcement Learning: Successful Examples Using Sparse Coarse Coding</em></a>,
                    NeurIPS 1995.
                </li>
                <li>
                    J. S. Albus,{" "}
                    <a href="https://doi.org/10.1115/1.3426922" target="_blank" rel="noopener noreferrer">
                        <em>A New Approach to Manipulator Control: The Cerebellar Model Articulation Controller (CMAC)</em></a>,
                    Journal of Dynamic Systems, Measurement, and Control 97(3), 1975.
                </li>
                <li>
                    A. W. Moore,{" "}
                    <a href="https://doi.org/10.48456/tr-209" target="_blank" rel="noopener noreferrer">
                        <em>Efficient memory-based learning for robot control</em></a>, University of Cambridge, 1990.
                </li>
                <li>
                    R. S. Sutton, A. G. Barto,{" "}
                    <a href="http://incompleteideas.net/book/the-book-2nd.html" target="_blank" rel="noopener noreferrer">
                        <em>Reinforcement Learning: An Introduction</em></a>, 2nd ed., MIT Press, 2018. Chapters 9–11.
                </li>
            </ul>
        </>
    )
}

export default FunctionApproximationPage
