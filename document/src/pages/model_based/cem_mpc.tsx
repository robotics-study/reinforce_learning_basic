import {T, useTr} from "../../libs/i18n";
import {BlockMath, InlineMath} from "../../components/math/Tex";
import Terms from "../../components/math/Terms";
import Proof from "../../components/Proof";
import Pseudocode from "../../components/Pseudocode";
import Source from "../../components/Source";
import TrainingLab from "../../components/lab/TrainingLab";
import {DynamicsScene} from "../../components/lab/scenes_model_based";
import python from "../../../../python/rl/model_based/cem_mpc.py?raw";
import typescript from "../../libs/rl/algorithms/model_based/cem_mpc.ts?raw";

const NLL = "\\begin{gathered} p_\\phi(\\Delta \\mid s, a) = \\mathcal{N}\\big(\\mu_\\phi(s,a),\\ \\operatorname{diag}\\sigma_\\phi^2(s,a)\\big), \\qquad \\Delta = s' - s \\\\[4pt] L(\\phi) = \\mathbb{E}_{(s,a,s') \\sim D}\\Big[\\sum_i \\frac{(\\Delta_i - \\mu_{\\phi,i})^2}{\\sigma_{\\phi,i}^2} + \\log \\sigma_{\\phi,i}^2\\Big] \\end{gathered}"
const MIXTURE = "\\operatorname{Var}[\\Delta] = \\underbrace{\\frac1B\\sum_{b} \\sigma_b^2}_{\\text{aleatoric}} + \\underbrace{\\frac1B\\sum_{b} (\\mu_b - \\bar\\mu)^2}_{\\text{epistemic}}"
const OBJECTIVE = "\\begin{gathered} J(a_{0:H-1}) = \\frac1P \\sum_{p=1}^{P} \\sum_{t=0}^{H-1} r\\big(s^{(p)}_{t+1}, a_t\\big) \\\\[4pt] s^{(p)}_{t+1} = s^{(p)}_t + \\mu_{b(p)}\\big(s^{(p)}_t, a_t\\big) + \\sigma_{b(p)}\\big(s^{(p)}_t, a_t\\big)\\,\\xi^{(p)}_t \\end{gathered}"
const CEM = "m_t \\leftarrow \\frac1K\\sum_{i \\in E} a^{(i)}_t, \\qquad v_t \\leftarrow \\frac1K\\sum_{i \\in E} \\big(a^{(i)}_t - m_t\\big)^2"
const MPPI = "m_t \\leftarrow \\frac{\\sum_i w_i\\, a^{(i)}_t}{\\sum_i w_i}, \\qquad w_i = \\exp\\!\\Big(\\frac{J(a^{(i)}) - \\max_j J(a^{(j)})}{\\lambda}\\Big)"
const RECURSION = "\\begin{aligned} e_{k+1} &= \\lVert \\hat f(\\hat s_k, a_k) - f(s_k, a_k) \\rVert \\\\ &\\le \\lVert \\hat f(\\hat s_k, a_k) - f(\\hat s_k, a_k) \\rVert + \\lVert f(\\hat s_k, a_k) - f(s_k, a_k) \\rVert \\\\ &\\le \\epsilon + L\\, e_k \\end{aligned}"
const BOUND = "e_k \\;\\le\\; \\epsilon \\sum_{j=0}^{k-1} L^j \\;=\\; \\epsilon\\,\\frac{L^k - 1}{L - 1} \\qquad (L \\ne 1)"

const PSEUDOCODE = `D = one episode of random actions
for each episode:
    train every network b on its own bootstrap sample of D                # 1
    m = 0 for all H planned actions
    for each decision:
        v = initial variance
        repeat I times:
            draw N action sequences from Normal(m, v), clip to limits     # 2
            for each sequence and each particle p:
                roll out s with network b(p), sampling its noise          # 3
            J = return of each sequence, averaged over particles
            m, v = mean and variance of the K best sequences              # 4
        execute m[0] and observe the next state                           # 5
        shift m by one decision, append 0                                 # 6
    add the episode to D`

const CemMpcPage = () => {
    const t = useTr()
    return (
        <>
            <T
                en={<p>
                    A model-free agent throws away most of what a transition says. It keeps the reward and forgets how the state
                    moved. If we fit the motion itself, a few hundred transitions can be enough to control a simple robot, because
                    the same physics applies to every goal and every action sequence. This page follows PETS (Chua et al., 2018):
                    an ensemble of neural networks learns the dynamics, and a sampling-based planner searches for good actions in
                    it at every step. The pendulum below swings up after two or three episodes, 20 to 30 simulated seconds.
                </p>}
                ko={<p>
                    model-free agent는 transition에 담긴 정보를 대부분 버린다. 보상만 쓰고 상태가 어떻게 움직였는지는 배우지 않는다. 움직임
                    자체를 배우면 transition 수백 개로도 간단한 로봇을 제어할 수 있다. 목표나 action sequence가 달라져도 물리 법칙은 같기 때문이다. 이
                    페이지는 PETS(Chua et al., 2018)를 따른다. 신경망 여러 개가 dynamics를 배우고, sampling-based planner가 매 스텝 그 모델 안에서
                    좋은 행동을 찾는다. 아래의 진자는 episode 두세 번, 시뮬레이션 시간으로 20~30초 만에 똑바로 선다.
                </p>}
            />

            <h2>{t("Probabilistic Ensemble Dynamics Model", "Probabilistic ensemble dynamics model")}</h2>
            <T
                en={<>
                    <p>
                        The network predicts the change of the state, which is small and centred near zero, and it predicts a Gaussian
                        instead of a point. The Gaussian is trained by maximum likelihood:
                    </p>
                    <BlockMath math={NLL}/>
                    <Terms items={[
                        ["s, a, s'", "state, action, and next state. For the pendulum the state is the angle and the angular velocity"],
                        ["\\Delta", "change of the state in one decision; Δ with index i is one coordinate"],
                        ["\\mu_\\phi, \\sigma_\\phi^2", <><strong>new terms</strong>: predicted mean and variance, both outputs of the network</>],
                        ["\\phi", "weights of the network"],
                        ["\\mathcal{N}, \\operatorname{diag}", "normal distribution with independent coordinates"],
                        ["D", "all transitions collected so far"],
                        ["L(\\phi)", "negative log-likelihood, up to a factor and a constant"],
                    ]}/>
                    <p>
                        The first term divides the error by the variance, so the network can lower its loss by admitting that a
                        transition is noisy. The logarithm charges for that admission. At the minimum the variance equals the real
                        variance of the outcome. This part is called <strong>aleatoric</strong> uncertainty. It belongs to the
                        environment, and more data does not remove it.
                    </p>
                    <p>
                        A single network says nothing about states it has never seen. It returns a mean and a variance there as well,
                        and both are arbitrary. PETS therefore trains <InlineMath math="B"/> networks with different initial weights on
                        different bootstrap samples. Where there is data they agree. Elsewhere nothing forces them to, and their
                        disagreement measures the <strong>epistemic</strong> uncertainty, which more data does remove. The variance of
                        the mixture splits into the two parts:
                    </p>
                    <BlockMath math={MIXTURE}/>
                    <Terms items={[
                        ["\\Delta", "predicted change of one coordinate of the state"],
                        ["B", <><strong>new term</strong>: number of networks in the ensemble</>],
                        ["\\mu_b, \\sigma_b^2", "mean and variance predicted by network b"],
                        ["\\bar\\mu", "average of the B means"],
                    ]}/>
                    <p>
                        The disagreement is a heuristic. All networks share an architecture and most of the data, so they can also agree
                        on something wrong.
                    </p>
                </>}
                ko={<>
                    <p>
                        신경망은 상태의 변화량을 예측한다. 변화량은 작고 0 근처에 모여 있어 배우기 쉽다. 출력은 값 하나가 아닌 정규분포이고,
                        maximum likelihood로 학습한다.
                    </p>
                    <BlockMath math={NLL}/>
                    <Terms items={[
                        ["s, a, s'", "상태, 행동, 다음 상태. 진자에서는 각도와 각속도가 상태다"],
                        ["\\Delta", "결정 한 번 동안 상태가 변한 양. 아래첨자 i는 좌표 하나를 뜻한다"],
                        ["\\mu_\\phi, \\sigma_\\phi^2", <><strong>새로 추가된 항</strong>. 예측한 평균과 분산. 둘 다 신경망의 출력이다</>],
                        ["\\phi", "신경망의 가중치"],
                        ["\\mathcal{N}, \\operatorname{diag}", "좌표끼리 독립인 정규분포"],
                        ["D", "지금까지 모은 모든 transition"],
                        ["L(\\phi)", "negative log-likelihood. 상수배와 상수항은 뺐다"],
                    ]}/>
                    <p>
                        첫 항은 오차를 분산으로 나눈다. 그래서 신경망은 어떤 transition에 noise가 많다고 인정하면 손실을 줄일 수 있다. 로그 항은
                        그만큼 손실이 커진다. 손실이 최소일 때 분산은 결과의 실제 분산과 같다. 이것이{" "}
                        <strong>aleatoric</strong> 불확실성이다. 환경 자체의 성질이라 데이터를 더 모아도 없어지지 않는다.
                    </p>
                    <p>
                        신경망 하나로는 처음 보는 상태에 대해 얼마나 모르는지 알 수 없다. 그런 곳에서도 평균과 분산을 내놓지만 둘 다 근거가
                        없는 값이다. 그래서 PETS는 초기 가중치와 bootstrap sample이 서로 다른 신경망 <InlineMath math="B"/>개를 학습한다.
                        데이터가 있는 곳에서는 서로 답이 같아지고, 없는 곳에서는 같아질 이유가 없다. 이 차이가 <strong>epistemic</strong>{" "}
                        불확실성을 나타낸다. 데이터를 더 모으면 줄어드는 쪽이다. 혼합 분포의 분산은 두 부분으로 나뉜다.
                    </p>
                    <BlockMath math={MIXTURE}/>
                    <Terms items={[
                        ["\\Delta", "상태의 한 좌표가 변할 것으로 예측한 양"],
                        ["B", <><strong>새로 추가된 항</strong>. ensemble을 이루는 신경망의 수</>],
                        ["\\mu_b, \\sigma_b^2", "신경망 b가 예측한 평균과 분산"],
                        ["\\bar\\mu", "B개 평균의 평균"],
                    ]}/>
                    <p>
                        이 값은 heuristic이다. 신경망들은 구조가 같고 데이터도 대부분 같다. 그래서 틀린 답에 모두 동의할 수도 있다.
                    </p>
                </>}
            />

            <h2>{t("Planning with the Cross-Entropy Method", "Cross-entropy method를 쓴 planning")}</h2>
            <T
                en={<>
                    <p>
                        Given the current state, we look for the action sequence with the largest predicted return. Each candidate is
                        simulated by several particles. A particle keeps the same network for the whole rollout (called TS∞ in the
                        paper), so a network that is wrong stays consistently wrong and its effect is visible in the return:
                    </p>
                    <BlockMath math={OBJECTIVE}/>
                    <Terms items={[
                        ["a_{0:H-1}", "candidate sequence of H actions"],
                        ["J", "predicted return of the candidate"],
                        ["H", "planning horizon, in decisions"],
                        ["P, p", "number of particles, and the index of one. The demo uses one particle per network"],
                        ["b(p)", <><strong>new term</strong>: the network assigned to particle p for the whole rollout</>],
                        ["s^{(p)}_t", "state of particle p after t planned actions; all start at the real current state"],
                        ["\\mu_{b(p)}, \\sigma_{b(p)}", "mean change and standard deviation predicted by that network"],
                        ["\\xi^{(p)}_t", "standard normal noise"],
                        ["r", "reward function, assumed to be known"],
                    ]}/>
                    <p>
                        The objective is not convex, and its gradient through many network evaluations is unreliable. The cross-entropy
                        method (Rubinstein, 1999) only needs to evaluate it. It keeps a Gaussian over sequences, samples{" "}
                        <InlineMath math="N"/> of them, and refits the Gaussian to the <InlineMath math="K"/> best. Refitting by maximum
                        likelihood minimizes the cross-entropy to the distribution of the elites, which gives the method its name:
                    </p>
                    <BlockMath math={CEM}/>
                    <Terms items={[
                        ["m_t, v_t", "mean and variance of the sampling distribution for planned action t"],
                        ["a^{(i)}_t", "action t of sampled sequence i"],
                        ["E", <><strong>new term</strong>: the elite set, the K sequences with the largest J</>],
                        ["K", "size of the elite set"],
                    ]}/>
                    <p>
                        Only the first action is executed. Then the plan is recomputed from the state that was really reached. This is
                        model predictive control (MPC). The previous plan, shifted by one decision, is a good first guess.
                    </p>
                    <p>
                        <strong>MPPI</strong> (Williams et al., 2017) is a close relative that is popular on robots. It keeps all samples
                        and weights them by their exponentiated return:
                    </p>
                    <BlockMath math={MPPI}/>
                    <Terms items={[
                        ["m_t", "new mean of planned action t"],
                        ["a^{(i)}_t", "action t of sampled sequence i"],
                        ["w_i", "weight of sequence i, equal to 1 for the best one"],
                        ["J", "predicted return of a sequence"],
                        ["\\lambda", <><strong>new term</strong>: temperature. A small value keeps only the best sample, a large one averages everything</>],
                    ]}/>
                    <p>
                        The demo version leaves out the control-cost term of the original weights and keeps the sampling variance fixed.
                    </p>
                </>}
                ko={<>
                    <p>
                        현재 상태에서 출발해 예측 return이 가장 큰 action sequence를 찾는다. 후보마다 particle 여러 개로 시뮬레이션한다. particle 하나는
                        끝날 때까지 같은 신경망을 쓴다(논문의 TS∞). 그러면 틀린 신경망은 내내 같은 방식으로 틀리고, 그 영향이 return에
                        드러난다.
                    </p>
                    <BlockMath math={OBJECTIVE}/>
                    <Terms items={[
                        ["a_{0:H-1}", "행동 H개로 이루어진 후보 action sequence"],
                        ["J", "후보의 예측 return"],
                        ["H", "planning horizon. 결정 횟수로 센다"],
                        ["P, p", "particle의 수와 번호. 데모는 신경망마다 particle 하나를 쓴다"],
                        ["b(p)", <><strong>새로 추가된 항</strong>. particle p가 끝까지 쓰는 신경망</>],
                        ["s^{(p)}_t", "계획한 행동 t개를 한 뒤 particle p의 상태. 모든 particle은 실제 현재 상태에서 출발한다"],
                        ["\\mu_{b(p)}, \\sigma_{b(p)}", "그 신경망이 예측한 평균 변화량과 표준편차"],
                        ["\\xi^{(p)}_t", "표준정규 noise"],
                        ["r", "보상 함수. 안다고 가정한다"],
                    ]}/>
                    <p>
                        이 objective는 non-convex이고, 신경망을 여러 번 거친 기울기는 믿기 어렵다. cross-entropy method(Rubinstein, 1999)는
                        함수값만 있으면 된다. action sequence에 대한 정규분포를 두고 <InlineMath math="N"/>개를 뽑은 다음, 가장 좋은{" "}
                        <InlineMath math="K"/>개에 분포를 다시 맞춘다. maximum likelihood로 맞추는 것은 elite의 분포에 대한 cross-entropy를 최소화하는
                        것과 같다. 이름이 여기서 나왔다.
                    </p>
                    <BlockMath math={CEM}/>
                    <Terms items={[
                        ["m_t, v_t", "계획의 t번째 행동을 뽑는 분포의 평균과 분산"],
                        ["a^{(i)}_t", "i번째 sampled action sequence의 t번째 행동"],
                        ["E", <><strong>새로 추가된 항</strong>. J가 가장 큰 action sequence K개의 집합 (elite)</>],
                        ["K", "elite의 수"],
                    ]}/>
                    <p>
                        계획에서 첫 행동만 실행한다. 그다음 실제로 도착한 상태에서 replanning한다. 이것이 model predictive control(MPC)이다. 직전
                        계획을 한 칸 당겨 쓰면 좋은 초깃값이 된다.
                    </p>
                    <p>
                        <strong>MPPI</strong>(Williams et al., 2017)는 로봇에서 많이 쓰는 비슷한 방법이다. sample을 버리지 않고 return의
                        지수함수로 가중치를 준다.
                    </p>
                    <BlockMath math={MPPI}/>
                    <Terms items={[
                        ["m_t", "계획의 t번째 행동의 새 평균"],
                        ["a^{(i)}_t", "i번째 sampled action sequence의 t번째 행동"],
                        ["w_i", "i번째 action sequence의 가중치. 가장 좋은 것이 1이다"],
                        ["J", "action sequence의 예측 return"],
                        ["\\lambda", <><strong>새로 추가된 항</strong>. temperature. 작으면 가장 좋은 sample만 남고 크면 모두 평균한다</>],
                    ]}/>
                    <p>
                        데모의 MPPI는 원래 가중치에 있는 제어 비용 항을 뺐고, sample의 분산을 고정했다.
                    </p>
                </>}
            />

            <h2>{t("Compounding Model Error", "Compounding error")}</h2>
            <T
                en={<>
                    <p>
                        A rollout feeds predictions back into the model, so an error made at one step changes the input of all later
                        steps. If the dynamics can stretch differences between states by a factor <InlineMath math="L"/> per step, the
                        error after <InlineMath math="k"/> steps can grow like <InlineMath math="L^k"/> (proof below). For the pendulum
                        this happens near the top. There <InlineMath math="\ddot\theta \approx 15\,\theta"/>, so a small deviation
                        grows like <InlineMath math="e^{\sqrt{15}\,t}"/>, about 2,300 times in two seconds.
                    </p>
                    <p>
                        This explains a result of the demo that looks like a contradiction. After a few episodes the model predicts the
                        next angle to within about 0.01 rad, yet its prediction two seconds ahead is often wrong by whole turns. The
                        controller works anyway, because it looks only 1.2 s ahead and corrects the plan with a new measurement every 0.1 s.
                        The horizon has to balance two needs. A short one does not see that swinging away from the top pays off later. A
                        long one relies on predictions that are no longer true.
                    </p>
                </>}
                ko={<>
                    <p>
                        rollout은 예측값을 다시 모델에 넣는다. 한 스텝에서 생긴 오차가 그 뒤 모든 스텝의 입력을 바꾼다. dynamics가 두 상태의
                        차이를 스텝마다 최대 <InlineMath math="L"/>배로 벌린다면, <InlineMath math="k"/>스텝 뒤의 오차는{" "}
                        <InlineMath math="L^k"/> 꼴로 커질 수 있다(아래 증명). 진자에서는 꼭대기 근처가 그렇다. 그곳에서는{" "}
                        <InlineMath math="\ddot\theta \approx 15\,\theta"/>이므로 작은 차이가 <InlineMath math="e^{\sqrt{15}\,t}"/>로 커진다. 2초면
                        약 2,300배다.
                    </p>
                    <p>
                        그래서 데모에서 언뜻 모순처럼 보이는 결과가 나온다. episode 몇 번이 지나면 모델은 바로 다음 각도를 0.01 rad 정도의 오차로
                        맞힌다. 그런데 2초 뒤의 예측은 한 바퀴 넘게 어긋날 때가 많다. 그래도 제어는 잘된다. 1.2초 앞까지만 내다보고, 0.1초마다
                        새로 측정해 계획을 고치기 때문이다. planning horizon이 짧으면 꼭대기에서 멀어지는 쪽으로 흔드는 것이 나중에 더 큰 return을 준다는 것을 보지
                        못한다. 길면 이미 맞지 않는 예측에 기대게 된다.
                    </p>
                </>}
            />

            <h2>{t("Properties and Complexity", "성질과 복잡도")}</h2>
            <T
                en={<ul>
                    <li><strong>Sample-efficient.</strong> Every transition trains the model whatever its reward, and the planner finds
                        actions without further interaction.</li>
                    <li><strong>No optimality guarantee.</strong> CEM can settle on a local optimum, the horizon ignores later rewards, and
                        the planner is drawn to sequences whose return the model overestimates. Averaging over the ensemble is meant to
                        reduce this last effect.</li>
                    <li><strong>Expensive to act.</strong> One decision needs <InlineMath math="I \cdot N \cdot P \cdot H"/> network
                        evaluations. With 3 iterations, 64 candidates, 4 particles, and 12 steps that is 9,216. A policy network needs
                        one.</li>
                    <li><strong>The goal can change at any time</strong>, because the reward enters only in planning. A model-free policy
                        would have to be trained again.</li>
                </ul>}
                ko={<ul>
                    <li><strong>Sample efficiency가 좋다.</strong> 보상이 어떻든 모든 transition이 모델을 가르친다. planner는 환경을 더 쓰지 않고 행동을
                        찾는다.</li>
                    <li><strong>최적이라는 보장은 없다.</strong> CEM은 local optimum에 머물 수 있고, planning horizon 뒤의 보상은 무시된다. 또 planner는
                        모델이 return을 overestimate한 action sequence에 끌린다. ensemble의 평균은 이 마지막 문제를 줄이려는 것이다.</li>
                    <li><strong>행동할 때 계산이 많다.</strong> 결정 하나에 신경망을 <InlineMath math="I \cdot N \cdot P \cdot H"/>번
                        계산한다. 반복 3번, 후보 64개, particle 4개, 12스텝이면 9,216번이다. 정책 신경망은 한 번이면 된다.</li>
                    <li><strong>목표를 언제든 바꿀 수 있다.</strong> 보상은 planning할 때만 쓰이기 때문이다. model-free 정책이라면 다시 학습해야
                        한다.</li>
                </ul>}
            />

            <h2>{t("The Algorithm", "알고리즘")}</h2>
            <T
                en={<p>
                    Training happens between episodes and planning at every decision. A decision here lasts two simulator steps, 0.1 s.
                </p>}
                ko={<p>
                    학습은 episode 사이에 하고, planning은 결정할 때마다 한다. 여기서 결정 하나는 시뮬레이터 두 스텝, 0.1초다.
                </p>}
            />
            <Pseudocode code={PSEUDOCODE}/>
            <T
                en={<ol>
                    <li>Train on all data, with a separate resampled set for each network. If every network saw the same minibatches, only
                        the initial weights would differ.</li>
                    <li>Sample whole sequences. Independent noise per action is enough for a horizon this short.</li>
                    <li>Feed cosine and sine of the angle to the network, so that a full turn makes no difference. In this implementation all
                        candidates are simulated with the same noise. Otherwise a sequence could win by luck.</li>
                    <li>Refit to the elites. The variance shrinks with each iteration, which narrows the search.</li>
                    <li>Execute one action only. Running the whole plan open loop would expose the controller to the full compounded
                        error.</li>
                    <li>Reuse the plan. A common mistake is to keep the shrunken variance too. It must be reset, or the planner cannot
                        react to a surprise.</li>
                </ol>}
                ko={<ol>
                    <li>모은 데이터 전체로 학습하되 신경망마다 따로 다시 뽑은 sample을 쓴다. 모두 같은 minibatch를 보면 초기 가중치 말고는 차이가
                        없어진다.</li>
                    <li>action sequence를 통째로 뽑는다. planning horizon이 이 정도로 짧으면 행동마다 독립인 noise로 충분하다.</li>
                    <li>신경망에는 각도의 cos과 sin을 넣어 한 바퀴 돈 차이를 없앤다. 이 구현에서는 모든 후보를 같은 noise로 시뮬레이션한다.
                        그러지 않으면 운 좋은 action sequence가 뽑힐 수 있다.</li>
                    <li>elite에 분포를 다시 맞춘다. 반복할수록 분산이 줄어 search 범위가 좁아진다.</li>
                    <li>행동 하나만 실행한다. 계획 전체를 그대로 실행하면 누적된 오차를 전부 떠안게 된다.</li>
                    <li>계획을 재사용한다. 줄어든 분산까지 그대로 쓰는 실수가 흔하다. 분산은 처음 값으로 되돌려야 예상 밖의 일에 대응할 수
                        있다.</li>
                </ol>}
            />

            <Proof title={t("Bound on the open-loop prediction error", "Open-loop 예측 오차의 상계")}>
                <T
                    en={<>
                        <p>
                            <strong>Assumptions.</strong> The dynamics <InlineMath math="s_{k+1} = f(s_k, a_k)"/> are deterministic and{" "}
                            <InlineMath math="L"/>-Lipschitz in the state. The model <InlineMath math="\hat f"/> has one-step error at most{" "}
                            <InlineMath math="\epsilon"/> at every state the rollout visits. Both start at the same state and apply the
                            same actions.
                        </p>
                        <p><strong>Step 1.</strong> Insert <InlineMath math="f(\hat s_k, a_k)"/> and use the triangle inequality:</p>
                        <BlockMath math={RECURSION}/>
                        <Terms items={[
                            ["f, \\hat f", "real dynamics and learned model"],
                            ["s_k, \\hat s_k", "real and predicted state after k actions"],
                            ["a_k", "action, the same in both"],
                            ["e_k", "distance between the predicted and the real state after k steps"],
                            ["\\epsilon", "largest one-step error of the model"],
                            ["L", "Lipschitz constant of f in the state"],
                        ]}/>
                        <p><strong>Step 2.</strong> Unroll the recursion with <InlineMath math="e_0 = 0"/>:</p>
                        <BlockMath math={BOUND}/>
                        <Terms items={[
                            ["e_k", "prediction error after k steps"],
                            ["\\epsilon, L", "one-step error and Lipschitz constant"],
                            ["j", "steps since an error was made"],
                        ]}/>
                        <p>
                            For <InlineMath math="L < 1"/> the error stays below <InlineMath math="\epsilon/(1-L)"/>, for{" "}
                            <InlineMath math="L = 1"/> the sum is <InlineMath math="k\epsilon"/>, and for <InlineMath math="L > 1"/> the
                            bound grows exponentially. The bound is a worst case. The assumption on <InlineMath math="\epsilon"/> is
                            also strong: a rollout that drifts away from the data reaches states where the one-step error is larger.{" "}
                            <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                    ko={<>
                        <p>
                            <strong>가정.</strong> dynamics <InlineMath math="s_{k+1} = f(s_k, a_k)"/>는 deterministic하고 상태에 대해{" "}
                            <InlineMath math="L"/>-Lipschitz다. 모델 <InlineMath math="\hat f"/>의 한 스텝 오차는 rollout이 지나는 모든 상태에서{" "}
                            <InlineMath math="\epsilon"/>을 넘지 않는다. 둘은 같은 상태에서 출발해 같은 행동을 한다.
                        </p>
                        <p><strong>1단계.</strong> <InlineMath math="f(\hat s_k, a_k)"/>를 더하고 빼서 삼각부등식을 쓴다.</p>
                        <BlockMath math={RECURSION}/>
                        <Terms items={[
                            ["f, \\hat f", "실제 dynamics와 학습한 모델"],
                            ["s_k, \\hat s_k", "행동 k개 뒤의 실제 상태와 예측한 상태"],
                            ["a_k", "행동. 양쪽이 같다"],
                            ["e_k", "k스텝 뒤 예측과 실제의 거리"],
                            ["\\epsilon", "모델의 한 스텝 오차 가운데 가장 큰 값"],
                            ["L", "상태에 대한 f의 Lipschitz 상수"],
                        ]}/>
                        <p><strong>2단계.</strong> <InlineMath math="e_0 = 0"/>에서 점화식을 푼다.</p>
                        <BlockMath math={BOUND}/>
                        <Terms items={[
                            ["e_k", "k스텝 뒤의 예측 오차"],
                            ["\\epsilon, L", "한 스텝 오차와 Lipschitz 상수"],
                            ["j", "오차가 생긴 뒤 지난 스텝 수"],
                        ]}/>
                        <p>
                            <InlineMath math="L < 1"/>이면 오차는 <InlineMath math="\epsilon/(1-L)"/>을 넘지 않는다.{" "}
                            <InlineMath math="L = 1"/>이면 합이 <InlineMath math="k\epsilon"/>이고, <InlineMath math="L > 1"/>이면 상계가 지수적으로
                            커진다. 이 상계는 최악의 경우다. <InlineMath math="\epsilon"/>에 대한 가정도 강하다. rollout이 데이터에서 멀어지면 한
                            스텝 오차가 더 큰 상태에 도달하기 때문이다. <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                />
            </Proof>

            <h2>Demo</h2>
            <T
                en={<>
                    <p>
                        The first episode acts at random. Afterwards each episode is planned with the model learned so far, and the lab
                        updates once per episode, which can take several seconds. The right plot shows the real angle in blue. At every dot
                        each network starts from the real state and predicts two seconds ahead, given only the actions. Early on the orange
                        curves leave the blue one at once. Later they follow the swing closely and separate mainly near the top. A return
                        near 0 means the pendulum started almost upright, about −12 means one good swing, and −25 two.
                    </p>
                    <ul>
                        <li><code>model = true</code> plans with the simulator's equations. It succeeds from the first episode, and the
                            learned model reaches about the same returns by the third or fourth.</li>
                        <li><code>horizon = 4</code> looks only 0.4 s ahead. In our runs most episodes with the learned model then scored
                            between −50 and −150. Even the true model sometimes hangs at the bottom for a whole episode.</li>
                        <li><code>noise = 0.3</code> kicks the angular velocity at random in each of the two simulator steps. The kicks add
                            up to a standard deviation of about <InlineMath math="0.3\sqrt2 \approx 0.42"/> rad/s, and the aleatoric curve
                            settles close to it, while the epistemic curve stays far below. The returns drop, more with the learned model than with the true
                            one.</li>
                        <li><code>planner = mppi</code> performs like CEM here. <code>random</code> keeps the best of the same number of
                            uniformly drawn sequences. It also swings up, but the returns are lower on average.</li>
                        <li><code>ensemble = 1</code> does about as well on this task. The state has two dimensions and one episode covers
                            much of it, so there is little left for the ensemble to be unsure about.</li>
                    </ul>
                </>}
                ko={<>
                    <p>
                        첫 episode는 무작위로 행동한다. 그 뒤로는 그때까지 배운 모델로 planning한다. 화면은 episode마다 한 번 바뀌고, 한 번에 몇 초씩
                        걸릴 수 있다. 오른쪽 그림의 파란 선은 실제 각도다. 점마다 모든 신경망이 실제 상태에서 출발해 행동만 보고 2초 앞까지
                        예측한다. 처음에는 주황 선이 곧바로 파란 선을 벗어난다. 나중에는 흔들리는 움직임을 잘 따라가고 주로 꼭대기 근처에서
                        갈라진다. return이 0에 가까우면 거의 선 자세에서 출발한 것이고, −12 정도면 한 번, −25 정도면 두 번 흔들어 세운 것이다.
                    </p>
                    <ul>
                        <li><code>model = true</code>는 시뮬레이터의 식으로 planning한다. 첫 episode부터 성공한다. 학습한 모델도 서너 번째
                            episode면 비슷한 return을 낸다.</li>
                        <li><code>horizon = 4</code>는 0.4초 앞까지만 본다. 돌려 보니 학습한 모델로는 대부분의 episode가 −50에서 −150 사이에
                            머물렀다. 참 모델로도 가끔은 episode 내내 아래에 매달려 있다.</li>
                        <li><code>noise = 0.3</code>은 시뮬레이터 스텝마다 각속도를 무작위로 건드린다. 결정 하나에 두 번이므로 표준편차는 약{" "}
                            <InlineMath math="0.3\sqrt2 \approx 0.42"/> rad/s가 된다. aleatoric 곡선은 이 값 근처에 머물고 epistemic 곡선은 그보다
                            훨씬 낮다. return은 나빠지고, 참 모델보다 학습한 모델에서 더 많이 떨어진다.</li>
                        <li><code>planner = mppi</code>는 여기서 CEM과 비슷하다. <code>random</code>은 같은 수의 action sequence를 균등하게 뽑아 가장 좋은
                            것을 쓴다. 이것도 진자를 세우지만 평균 return이 더 낮다.</li>
                        <li><code>ensemble = 1</code>도 이 과제에서는 거의 같은 성적을 낸다. 상태가 2차원이라 episode 하나로도 상당 부분을
                            지나간다. ensemble이 잡아낼 불확실성이 별로 남지 않는다.</li>
                    </ul>
                </>}
            />
            <TrainingLab
                slug="cem_mpc"
                label={t("Learned dynamics and CEM on a pendulum", "진자의 dynamics 학습과 CEM")}
                xLabel={{en: "episode", ko: "episode"}}
                controls={[
                    {name: "model", values: ["learned", "true"]},
                    {name: "planner", values: ["cem", "mppi", "random"]},
                    {name: "horizon", values: [4, 12, 20]},
                    {name: "ensemble", values: [1, 4]},
                    {name: "noise", values: [0, 0.3]},
                ]}
                charts={[
                    {
                        title: {en: "Return per episode", ko: "episode별 return"}, yRange: [-155, 5],
                        series: [{metric: "return", label: {en: "return", ko: "return"}}],
                    },
                    {
                        title: {en: "Uncertainty of the velocity (rad/s)", ko: "각속도 예측의 불확실성 (rad/s)"}, yRange: [0, 0.6],
                        series: [
                            {metric: "aleatoric", label: {en: "aleatoric", ko: "aleatoric"}},
                            {metric: "epistemic", label: {en: "epistemic", ko: "epistemic"}},
                        ],
                    },
                ]}
                scene={({frame}) => <DynamicsScene arrays={frame.arrays}/>}
            />

            <h2>Implementation</h2>
            <Source section="model_based" slug="cem_mpc" python={python} typescript={typescript}/>

            <h2>References</h2>
            <ul>
                <li>
                    K. Chua, R. Calandra, R. McAllister, S. Levine,{" "}
                    <a href="https://arxiv.org/abs/1805.12114" target="_blank" rel="noopener noreferrer">
                        <em>Deep Reinforcement Learning in a Handful of Trials using Probabilistic Dynamics Models</em></a>, NeurIPS 2018.
                </li>
                <li>
                    R. Rubinstein,{" "}
                    <a href="https://doi.org/10.1023/A:1010091220143" target="_blank" rel="noopener noreferrer">
                        <em>The Cross-Entropy Method for Combinatorial and Continuous Optimization</em></a>, Methodology and Computing
                    in Applied Probability 1, 1999.
                </li>
                <li>
                    G. Williams, P. Drews, B. Goldfain, J. M. Rehg, E. A. Theodorou,{" "}
                    <a href="https://arxiv.org/abs/1707.02342" target="_blank" rel="noopener noreferrer">
                        <em>Information Theoretic Model Predictive Control: Theory and Applications to Autonomous Driving</em></a>, 2017.
                </li>
            </ul>
        </>
    )
}

export default CemMpcPage
