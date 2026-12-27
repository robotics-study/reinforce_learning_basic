import {T, useTr} from "../../libs/i18n";
import {BlockMath, InlineMath} from "../../components/math/Tex";
import Terms from "../../components/math/Terms";
import Proof from "../../components/Proof";
import Pseudocode from "../../components/Pseudocode";
import Source from "../../components/Source";
import TrainingLab from "../../components/lab/TrainingLab";
import {ExplorationScene} from "../../components/lab/scenes_frontier";
import Ref from "./Ref";
import python from "../../../../python/rl/frontier/rnd.py?raw";
import typescript from "../../libs/rl/algorithms/frontier/rnd.ts?raw";

const PSEUDOCODE = `f = random network, frozen;  g = predictor network;  policy, V_E, V_I
repeat:
    run the policy for N steps, resetting the environment when an episode ends
    i[t] = || g(s[t+1]) - f(s[t+1]) ||^2                                      # 1
    i = i / (running std of the discounted intrinsic return)                  # 2
    A_E = GAE(e, V_E), cut at the end of every episode                        # 3
    A_I = GAE(i, V_I), carried on across episodes                             # 4
    A = c_E * A_E + c_I * A_I
    for a few epochs:
        PPO step on the policy with A;  regress V_E and V_I to their returns  # 5
        one Adam step on || g(s) - f(s) ||^2 over the visited states          # 6`

const COUNT = "r_t = e_t + \\beta\\, i_t, \\qquad i_t = \\frac{1}{\\sqrt{N(s_{t+1})}}"
const ICM = "\\begin{gathered} \\hat a_t = h\\big(\\phi(s_t), \\phi(s_{t+1})\\big), \\qquad \\hat\\phi_{t+1} = q\\big(\\phi(s_t), a_t\\big) \\\\[4pt] i_t = \\tfrac{\\eta}{2}\\,\\big\\lVert \\hat\\phi_{t+1} - \\phi(s_{t+1}) \\big\\rVert^2 \\end{gathered}"
const RND = "i_t = \\big\\lVert g(s_{t+1}; \\theta) - f(s_{t+1}) \\big\\rVert^2"
const TWO = "A_t = c_E\\, A^E_t + c_I\\, A^I_t"
const WALK = "\\begin{gathered} h_0 = 1 + \\tfrac12 h_0 + \\tfrac12 h_1, \\qquad h_L = 0 \\\\[4pt] h_k = 1 + \\tfrac12 h_{k-1} + \\tfrac12 h_{k+1} \\quad (0 < k < L) \\end{gathered}"
const SUM = "h_0 = \\sum_{k=0}^{L-1} d_k = \\sum_{k=0}^{L-1} 2(k+1) = L(L+1)"

const RndPage = () => {
    const t = useTr()
    return (
        <>
            <T
                en={<p>
                    An agent that has never received a reward has nothing to learn from. PPO, DQN, and every other method so far
                    then behave like random motion. Intrinsic motivation gives the agent a second reward for reaching something
                    unfamiliar. Random Network Distillation (Burda et al., 2018) computes this bonus with two small networks and
                    was the first method to score above the average human on the Atari game Montezuma's Revenge without
                    demonstrations or access to the state of the emulator.
                </p>}
                ko={<p>
                    보상을 한 번도 받지 못한 agent는 배울 것이 없다. PPO든 DQN이든 지금까지 나온 방법은 이때 모두 무작위로 움직이는 것과
                    같아진다. Intrinsic motivation은 낯선 것에 도달하면 두 번째 보상을 준다. Random Network
                    Distillation(Burda et al., 2018)은 작은 신경망 두 개로 이 bonus를 계산한다. Demonstration이나 에뮬레이터 내부 상태를 쓰지 않고
                    Atari 게임 Montezuma's Revenge에서 사람 평균을 넘은 첫 방법이다.
                </p>}
            />

            <h2>{t("Sparse Rewards and Count-Based Bonuses", "Sparse reward와 count-based bonus")}</h2>
            <T
                en={<>
                    <p>
                        Random exploration is slow because its steps often cancel each other. In a corridor of <InlineMath math="L"/> cells a
                        random walk needs about <InlineMath math="L^2"/> steps to reach the far end (proof below), and in a maze with
                        narrow doors much more. If the episode is cut off earlier, the reward is practically never seen. The remedy
                        with the clearest theory is to count visits and give rare states a larger bonus:
                    </p>
                    <BlockMath math={COUNT}/>
                    <Terms items={[
                        ["r_t", "reward used for learning"],
                        ["e_t", "extrinsic reward, the one that defines the task"],
                        ["i_t", <><strong>new term</strong>: intrinsic reward, the exploration bonus</>],
                        ["N(s_{t+1})", "number of times the state reached at this step has been visited"],
                        ["\\beta", "weight of the bonus"],
                    ]}/>
                    <p>
                        The square root matches the rate at which the error of an average shrinks with the number of samples. In small
                        finite MDPs, a bonus of <InlineMath math="\beta/\sqrt{N(s,a)}"/> added inside the Bellman equation comes with a
                        guarantee of near-optimal behaviour after polynomially many steps (Strehl &amp; Littman, 2008). With images or
                        joint angles almost every state is visited once, so the raw count carries no information. Bellemare et al.
                        (2016) derive a <em>pseudo-count</em> from a density model that generalizes between similar states.
                    </p>
                </>}
                ko={<>
                    <p>
                        무작위 exploration이 느린 까닭은 방금 간 길을 자꾸 되돌아오기 때문이다. 칸이 <InlineMath math="L"/>개인 복도에서 random walk가 끝에
                        닿으려면 대략 <InlineMath math="L^2"/>스텝이 걸린다(아래 증명). 좁은 문이 있는 미로에서는 훨씬 더 걸린다. 그 전에 episode가
                        끊기면 보상을 볼 일이 사실상 없다. 이론이 가장 분명한 해결책은 방문 횟수를 세어 드물게 간 상태에 보상을 더 주는 것이다.
                    </p>
                    <BlockMath math={COUNT}/>
                    <Terms items={[
                        ["r_t", "학습에 쓰는 보상"],
                        ["e_t", "extrinsic 보상. 과제를 정의하는 원래 보상이다"],
                        ["i_t", <><strong>새로 추가된 항</strong>. intrinsic 보상, 곧 exploration bonus</>],
                        ["N(s_{t+1})", "이번 스텝에 도달한 상태를 지금까지 방문한 횟수"],
                        ["\\beta", "bonus의 가중치"],
                    ]}/>
                    <p>
                        제곱근은 평균의 오차가 sample 수에 따라 줄어드는 속도와 같다. 작고 유한한 MDP에서 Bellman equation 안에{" "}
                        <InlineMath math="\beta/\sqrt{N(s,a)}"/>를 더하면, 다항식 개수의 스텝 뒤에는 최적에 가깝게 행동한다는 보장이 있다(Strehl
                        &amp; Littman, 2008). 영상이나 관절각이 상태이면 거의 모든 상태를 한 번씩만 방문하므로 횟수에 정보가 없다. Bellemare et
                        al.(2016)은 비슷한 상태끼리 일반화하는 density model에서 <em>pseudo-count</em>를 유도했다.
                    </p>
                </>}
            />

            <h2>{t("Prediction Error and the Noisy-TV Problem", "예측 오차와 noisy-TV 문제")}</h2>
            <T
                en={<>
                    <p>
                        Novelty can also be measured by the prediction error. Train a model to predict the next state, and use its error as the bonus. Where the
                        agent has been often, the model is good and the bonus disappears. The trouble is randomness. A television
                        that shows a random channel can never be predicted, so its bonus never falls, and the agent stays in front of
                        it. This is the <em>noisy-TV problem</em>.
                    </p>
                    <p>
                        The Intrinsic Curiosity Module (Pathak et al., 2017) predicts in a learned feature space. The features are
                        trained by an inverse model that has to recover the action from two successive states, so they have no reason
                        to encode what the action does not influence:
                    </p>
                    <BlockMath math={ICM}/>
                    <Terms items={[
                        ["\\phi", "feature encoder, trained through the inverse model h"],
                        ["h, \\hat a_t", "inverse model and its guess of the action"],
                        ["q, \\hat\\phi_{t+1}", "forward model and its prediction of the next features"],
                        ["s_t, a_t, s_{t+1}", "state, action, next state"],
                        ["\\eta", "scale of the bonus"],
                        ["i_t", "intrinsic reward: error of the forward model"],
                    ]}/>
                    <p>
                        Such features ignore, for example, moving leaves. They do not solve the case where the agent holds the remote control, because then
                        the noise does depend on the action. Burda et al. (2018, large-scale study) show agents trapped in exactly
                        this way. The demo has a simpler version, the <code>forward</code> bonus, which predicts the raw next
                        observation and has no learned features.
                    </p>
                </>}
                ko={<>
                    <p>
                        Novelty는 예측 오차로도 잴 수 있다. 다음 상태를 예측하는 모델을 학습하고 그 오차를 보상으로 준다. 자주 간 곳에서는 모델이
                        정확해져 bonus가 사라진다. 문제는 무작위성이다. 채널이 무작위로 바뀌는 TV는 아무리 봐도 예측할 수 없다. Bonus가 줄지
                        않으니 agent는 TV 앞을 떠나지 않는다. 이것을 <em>noisy-TV 문제</em>라고 한다.
                    </p>
                    <p>
                        Intrinsic Curiosity Module(Pathak et al., 2017)은 학습한 feature space에서 예측한다. Feature는 연속한 두 상태를 보고 그
                        사이의 행동을 맞히는 inverse 모델로 학습한다. 그래서 행동이 영향을 주지 않는 것은 feature에 담길 이유가 없다.
                    </p>
                    <BlockMath math={ICM}/>
                    <Terms items={[
                        ["\\phi", "feature encoder. Inverse 모델 h를 통해 학습한다"],
                        ["h, \\hat a_t", "inverse 모델과 그것이 추측한 행동"],
                        ["q, \\hat\\phi_{t+1}", "forward 모델과 그것이 예측한 다음 feature"],
                        ["s_t, a_t, s_{t+1}", "상태, 행동, 다음 상태"],
                        ["\\eta", "bonus의 크기"],
                        ["i_t", "intrinsic 보상. Forward 모델의 오차다"],
                    ]}/>
                    <p>
                        바람에 흔들리는 나뭇잎은 이렇게 무시할 수 있다. Agent가 TV 리모컨을 쥐고 있으면 소용이 없다. Noise가 행동에 따라 바뀌기
                        때문이다. Burda et al.(2018)의 대규모 실험에서 agent가 이런 식으로 TV 앞을 떠나지 못했다. 데모에는 더 단순한{" "}
                        <code>forward</code> bonus를 넣었다. Feature를 학습하지 않고 다음 관측을 그대로 예측한다.
                    </p>
                </>}
            />

            <h2>Random Network Distillation</h2>
            <T
                en={<>
                    <p>
                        RND changes the prediction problem. The target is no longer the future. It is the output of a fixed network
                        with random weights, evaluated at the state the agent has just reached:
                    </p>
                    <BlockMath math={RND}/>
                    <Terms items={[
                        ["i_t", "intrinsic reward"],
                        ["s_{t+1}", "state (or observation) reached at this step"],
                        ["f", <><strong>new term</strong>: target network with random weights that never change</>],
                        ["g(\\cdot\\,; \\theta)", <><strong>new term</strong>: predictor network, trained on the visited states to imitate f</>],
                        ["\\theta", "weights of the predictor"],
                    ]}/>
                    <p>
                        The target is a deterministic function of its input and the predictor is large enough to represent it, so the
                        error can be driven to zero on any set of states that keeps recurring. What remains large is the error on
                        states unlike those seen before. A television with a finite number of channels yields no more bonus once every channel has been seen. One that shows fresh noise forever would still produce inputs the predictor has not
                        met, so RND weakens the problem without removing it in general.
                    </p>
                    <p>
                        <strong>Intrinsic returns ignore episode boundaries.</strong> A dangerous jump into an unknown room may end the
                        game. If the intrinsic return were cut there, the agent would learn to avoid such states. RND therefore lets the intrinsic
                        stream continue into the next episode. The extrinsic return must still be cut, otherwise the agent could collect an
                        easy reward near the start, die, and repeat. Because returns are linear in the reward, two value functions can
                        be learned separately and their advantages added:
                    </p>
                    <BlockMath math={TWO}/>
                    <Terms items={[
                        ["A_t", "advantage used in the PPO objective"],
                        ["A^E_t", "episodic advantage of the extrinsic reward, from its own critic"],
                        ["A^I_t", <><strong>new term</strong>: non-episodic advantage of the intrinsic reward, from a second critic</>],
                        ["c_E, c_I", "weights of the two streams (2 and 1 in the demo)"],
                    ]}/>
                    <p>
                        The size of the prediction error depends on the networks and falls by orders of magnitude during training.
                        Dividing it by a running standard deviation of the intrinsic return keeps the bonus on one scale. The paper
                        also normalizes the observations before they enter <InlineMath math="f"/> and <InlineMath math="g"/>.
                    </p>
                </>}
                ko={<>
                    <p>
                        RND는 예측할 대상을 바꾼다. 미래를 예측하지 않는다. Agent가 방금 도달한 상태를 가중치가 무작위로 고정된 신경망에 넣고, 그
                        출력을 맞힌다.
                    </p>
                    <BlockMath math={RND}/>
                    <Terms items={[
                        ["i_t", "intrinsic 보상"],
                        ["s_{t+1}", "이번 스텝에 도달한 상태(또는 관측)"],
                        ["f", <><strong>새로 추가된 항</strong>. 가중치가 무작위이고 절대 바뀌지 않는 target 신경망</>],
                        ["g(\\cdot\\,; \\theta)", <><strong>새로 추가된 항</strong>. 방문한 상태에서 f를 흉내 내도록 학습하는 predictor 신경망</>],
                        ["\\theta", "predictor의 가중치"],
                    ]}/>
                    <p>
                        Target은 입력이 같으면 출력도 같고, predictor는 target을 표현할 수 있을 만큼 크다. 그래서 되풀이해 나타나는 상태에서는
                        오차를 0에 가깝게 줄일 수 있다. 지금까지 본 것과 닮지 않은 상태에서만 오차가 크게 남는다. 채널 수가 유한한 TV는 모든 채널을
                        보고 나면 bonus가 사라진다. 끝없이 새로운 noise를 보여 주는 TV라면 predictor가 만나지 못한 입력이 계속 나온다. RND는 문제를
                        완화하지만 모든 경우에 없애지는 못한다.
                    </p>
                    <p>
                        <strong>Intrinsic return은 episode 경계를 무시한다.</strong> 모르는 방으로 위험하게 뛰어들면 게임이 끝날 수 있다.
                        Intrinsic return을 거기서 끊으면 agent가 그런 상태를 피하도록 학습한다. 그래서 RND는 intrinsic 보상의 합을 다음
                        episode까지 이어 간다. Extrinsic return은 반드시 끊어야 한다. 끊지 않으면 출발점 근처의 쉬운 보상만 받고 죽기를
                        되풀이할 수 있다. Return은 보상에 대해 선형이므로 value function 두 개를 따로 배우고 advantage를 더하면 된다.
                    </p>
                    <BlockMath math={TWO}/>
                    <Terms items={[
                        ["A_t", "PPO objective에 쓰는 advantage"],
                        ["A^E_t", "extrinsic 보상의 advantage. Episode마다 끊고, 전용 critic으로 계산한다"],
                        ["A^I_t", <><strong>새로 추가된 항</strong>. intrinsic 보상의 advantage. 끊지 않고, 두 번째 critic으로 계산한다</>],
                        ["c_E, c_I", "두 advantage의 가중치(데모에서는 2와 1)"],
                    ]}/>
                    <p>
                        예측 오차의 크기는 신경망에 따라 다르고 학습하는 동안 몇 자릿수씩 줄어든다. Intrinsic return의 표준편차를 계속 추정해 나눠
                        주면 bonus의 크기가 일정하게 유지된다. 논문은 <InlineMath math="f"/>와 <InlineMath math="g"/>에 넣는 관측도
                        정규화한다.
                    </p>
                </>}
            />

            <h2>{t("Properties and Complexity", "성질과 복잡도")}</h2>
            <T
                en={<ul>
                    <li><strong>No guarantee.</strong> The theory of count bonuses covers finite MDPs. For RND the error is a heuristic
                        measure of novelty that depends on how the networks generalize.</li>
                    <li><strong>The reward is non-stationary.</strong> The bonus of a state decreases with every visit, so the policy is trained on a changing objective. On-policy methods such as PPO cope with this better than a large replay buffer.</li>
                    <li><strong>The optimal policy can change</strong> while the bonus is large. It fades as the predictor learns,
                        which leaves the original task.</li>
                    <li><strong>Cost</strong>: per step one extra forward pass of two networks, plus training of the predictor. Memory
                        does not grow with the number of states, unlike a table of counts.</li>
                    <li><strong>Local exploration only.</strong> The agent still has to walk to the frontier in every episode.
                        Go-Explore (Ecoffet et al., 2019) stores promising states and returns to them first. Never Give Up (Badia et
                        al., 2020) adds a second bonus that is reset in each episode.</li>
                    <li><strong>In language models</strong> the same idea returns: count-based (Zhang et al., 2025) and other novelty
                        bonuses have been added to the sparse right-or-wrong rewards of GRPO.</li>
                </ul>}
                ko={<ul>
                    <li><strong>보장이 없다.</strong> Count-based bonus의 이론은 유한한 MDP에 대한 것이다. RND의 오차는 새로움을 재는 경험적인
                        척도이고, 신경망이 어떻게 일반화하는지에 좌우된다.</li>
                    <li><strong>보상이 계속 변한다.</strong> 한 상태의 bonus는 방문할 때마다 줄어들고, 정책은 계속 바뀌는 objective로 학습한다. 커다란
                        replay buffer보다 PPO 같은 on-policy 방법이 이런 상황에 잘 맞는다.</li>
                    <li><strong>Optimal policy가 달라질 수 있다.</strong> Bonus가 클 때 그렇다. Predictor가 배울수록 bonus는 줄고 원래 과제가
                        남는다.</li>
                    <li><strong>비용</strong>: 스텝마다 신경망 두 개의 forward pass가 더 들고 predictor를 학습해야 한다. 횟수를 적는 표와 달리 메모리가
                        상태 수에 따라 늘지 않는다.</li>
                    <li><strong>가까운 곳의 exploration에 그친다.</strong> Episode마다 아는 영역의 가장자리까지 다시 걸어가야 한다. Go-Explore(Ecoffet et
                        al., 2019)는 유망한 상태를 저장해 두고 먼저 그곳으로 돌아간다. Never Give Up(Badia et al., 2020)은 episode마다
                        초기화되는 bonus를 하나 더 쓴다.</li>
                    <li><strong>언어 모델에서도</strong> 같은 생각을 쓴다. 맞고 틀림만 알려 주는 GRPO의 sparse reward에 count-based bonus(Zhang
                        et al., 2025)를 비롯한 novelty bonus를 더한 연구들이 있다.</li>
                </ul>}
            />

            <h2>{t("The Algorithm", "알고리즘")}</h2>
            <T
                en={<p>
                    PPO with two critics, plus one regression problem that runs alongside. In our implementation the policy and both
                    critics are tables over the cells, so success or failure in the demo is due to exploration and not to function
                    approximation. Only the bonus uses networks.
                </p>}
                ko={<p>
                    Critic이 두 개인 PPO에 regression 문제 하나를 곁들인 것이다. 이 구현에서는 정책과 두 critic을 칸마다 값을 적는 표로 두었다. 그래서
                    데모의 성패는 function approximation이 아니라 exploration에서 갈린다. 신경망은 bonus 계산에만 쓴다.
                </p>}
            />
            <Pseudocode code={PSEUDOCODE}/>
            <T
                en={<ol>
                    <li>Compute the bonus from the state that was <em>reached</em>, before training the predictor on it. After training, the
                        novelty of this batch would already be gone.</li>
                    <li>Normalize by the standard deviation of the intrinsic <em>return</em>. Do not subtract a mean: a bonus that turns negative
                        would punish familiar states.</li>
                    <li>The extrinsic stream is ordinary GAE. A true termination removes the bootstrap, a time limit does not.</li>
                    <li>In the intrinsic stream the successor of the last state of an episode is the first state of the next one. Using
                        the terminal state here is a common mistake.</li>
                    <li>Policy and critics are updated on the mixed advantage and on their own returns.</li>
                    <li>If the predictor learns too fast, the bonus vanishes before the policy has reacted. If it learns too slowly, the
                        agent keeps revisiting known places. The paper trains it on a fraction of the samples, and we use all of
                        them because there is only one environment.</li>
                </ol>}
                ko={<ol>
                    <li>Bonus는 <em>도달한</em> 상태로 계산하고, 그 상태로 predictor를 학습시키기 전에 계산한다. 학습한 뒤에는 이번 batch의 새로움이
                        이미 사라진다.</li>
                    <li>Intrinsic <em>return</em>의 표준편차로 나눈다. 평균은 빼지 않는다. Bonus가 음수가 되면 익숙한 상태에 벌을 주게
                        된다.</li>
                    <li>Extrinsic 쪽은 보통의 GAE다. 진짜 종료에서는 bootstrap을 없애고, 시간 제한에서는 남긴다.</li>
                    <li>Intrinsic 쪽에서는 episode 마지막 상태의 다음 상태가 새 episode의 첫 상태다. 여기에 terminal state를 쓰는 실수가 흔하다.</li>
                    <li>정책은 섞은 advantage로, critic들은 각자의 return으로 갱신한다.</li>
                    <li>Predictor가 너무 빨리 배우면 정책이 반응하기도 전에 bonus가 사라진다. 너무 느리면 아는 곳을 자꾸 다시 찾는다. 논문은 sample의
                        일부로만 학습하고, 여기서는 환경이 하나뿐이라 전부 쓴다.</li>
                </ol>}
            />

            <Proof title={t("Expected time of a random walk down a corridor", "복도에서 random walk가 끝에 닿는 데 걸리는 시간")}>
                <T
                    en={<>
                        <p>
                            Assume cells <InlineMath math="0, 1, \ldots, L"/>. Each step moves left or right with probability ½, and a
                            move to the left of cell 0 leaves the agent where it is. Let <InlineMath math="h_k"/> be the expected number
                            of steps from cell <InlineMath math="k"/> to cell <InlineMath math="L"/>. Conditioning on the first step
                            gives
                        </p>
                        <BlockMath math={WALK}/>
                        <Terms items={[
                            ["h_k", "expected number of steps from cell k to cell L"],
                            ["L", "length of the corridor"],
                        ]}/>
                        <p>
                            Write <InlineMath math="d_k = h_k - h_{k+1}"/>. The first equation says{" "}
                            <InlineMath math="d_0 = 2"/>. The second rearranges to <InlineMath math="d_k = d_{k-1} + 2"/>. Hence{" "}
                            <InlineMath math="d_k = 2(k+1)"/>, and since <InlineMath math="h_L = 0"/>,
                        </p>
                        <BlockMath math={SUM}/>
                        <Terms items={[
                            ["d_k", "expected number of steps from cell k to cell k + 1"],
                            ["h_0", "expected number of steps from the start to the end"],
                            ["L", "length of the corridor"],
                        ]}/>
                        <p>
                            The shortest path in the demo maze has 38 moves. A straight corridor of that length would take a random walk 1,482
                            steps on average. An episode of the demo ends after 100. <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                    ko={<>
                        <p>
                            칸 <InlineMath math="0, 1, \ldots, L"/>이 있다고 하자. 매 스텝 확률 ½로 왼쪽이나 오른쪽으로 가고, 0번 칸에서 왼쪽으로
                            가려 하면 제자리에 남는다. <InlineMath math="k"/>번 칸에서 <InlineMath math="L"/>번 칸까지 걸리는 스텝 수의
                            기댓값을 <InlineMath math="h_k"/>라 하자. 첫 스텝의 결과로 나눠 쓰면 다음과 같다.
                        </p>
                        <BlockMath math={WALK}/>
                        <Terms items={[
                            ["h_k", "k번 칸에서 L번 칸에 닿을 때까지 걸리는 스텝 수의 기댓값"],
                            ["L", "복도의 길이"],
                        ]}/>
                        <p>
                            <InlineMath math="d_k = h_k - h_{k+1}"/>로 두자. 첫 식에서 <InlineMath math="d_0 = 2"/>이고, 둘째 식을 정리하면{" "}
                            <InlineMath math="d_k = d_{k-1} + 2"/>다. 따라서 <InlineMath math="d_k = 2(k+1)"/>이고,{" "}
                            <InlineMath math="h_L = 0"/>이므로 다음을 얻는다.
                        </p>
                        <BlockMath math={SUM}/>
                        <Terms items={[
                            ["d_k", "k번 칸에서 k + 1번 칸에 닿을 때까지 걸리는 스텝 수의 기댓값"],
                            ["h_0", "출발점에서 끝까지 걸리는 스텝 수의 기댓값"],
                            ["L", "복도의 길이"],
                        ]}/>
                        <p>
                            데모 미로의 최단 경로는 38번 이동이다. 길이가 같은 곧은 복도였다면 random walk로 평균 1,482스텝이 걸린다. 데모의
                            episode는 100스텝에서 끝난다. <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                />
            </Proof>

            <h2>Demo</h2>
            <T
                en={<>
                    <p>
                        The only reward is at G, six rooms and 38 moves from the start S, and an episode lasts at most 100 steps. The left map
                        shows where the agent has been, the right one the current bonus. The bright region on the right shrinks as the agent explores. In our runs with eight seeds, RND reached the goal reliably after
                        40,000 to 100,000 steps and stayed at 100% success. With <code>bonus</code> set to <code>none</code> no seed ever
                        found the reward, and only half to two thirds of the cells were visited. Exact counts, available here because the
                        maze is small, are faster than RND.
                    </p>
                    <p>
                        Now switch on <code>noisy_tv</code>, a television visible from the lower left corner of the first room that shows one of eight random
                        channels. With the <code>forward</code> bonus the agent stays near the TV: in all eight seeds the agent spent about 98% of its time there. The right map shows that the unvisited rooms would give a larger bonus, but the value estimates only cover cells the agent has been to. RND solved the maze in six of the eight seeds. In the other two it went back to the corner often
                        and had not reached the goal when the run ended.
                    </p>
                </>}
                ko={<>
                    <p>
                        보상은 G에만 있다. 출발점 S에서 방 여섯 개를 지나 38번 움직여야 닿고, episode는 길어야 100스텝이다. 왼쪽 지도는 agent가 다닌
                        곳, 오른쪽 지도는 지금 칸마다 받을 수 있는 bonus다. Exploration이 진행되면 오른쪽의 밝은 영역이 점점 밀려난다. Seed 여덟 개로
                        돌려 보니 RND는 40,000~100,000스텝 사이에 목표에 안정적으로 도달했고 끝까지 성공률 100%를 유지했다. <code>bonus</code>를{" "}
                        <code>none</code>으로 두면 어떤 seed도 보상을 찾지 못했고, 방문한 칸도 절반에서 3분의 2 정도에 그쳤다. 미로가 작아서 쓸 수
                        있는 정확한 방문 횟수는 RND보다 빠르다.
                    </p>
                    <p>
                        <code>noisy_tv</code>를 켜면 첫 방의 왼쪽 아래 구석에서 TV가 보이고, 여덟 채널 중 하나가 무작위로 나온다.{" "}
                        <code>forward</code> bonus를 쓰는 agent는 여기에 머문다. 여덟 seed 모두 시간의 98% 정도를 TV 앞에서 보냈다. 오른쪽 지도를 보면 가 보지 않은 방의 bonus가 더 크지만, value 추정은 가 본 칸에만 있으므로 agent는 이것을 모른다. RND는 여덟 중 여섯
                        seed에서 미로를 풀었다. 나머지 둘은 구석으로 자주 돌아갔고, 실행이 끝날 때까지 목표에 닿지 못했다.
                    </p>
                </>}
            />
            <TrainingLab
                slug="rnd" fps={20}
                label={t("Exploration of a six-room maze", "방 여섯 개짜리 미로에서의 exploration")}
                xLabel={{en: "environment steps", ko: "환경 스텝"}}
                controls={[
                    {name: "bonus", values: ["none", "count", "forward", "rnd"]},
                    {name: "noisy_tv", values: [false, true]},
                    {name: "episodic", values: [false, true]},
                ]}
                charts={[
                    {
                        title: {en: "Share of episodes that reach the goal", ko: "목표에 도달한 episode의 비율"}, yRange: [0, 1],
                        series: [{metric: "success", label: {en: "success", ko: "성공률"}}],
                    },
                    {
                        title: {en: "Cells visited and time at the TV", ko: "방문한 칸과 TV 앞에 있던 시간"}, yRange: [0, 1],
                        series: [
                            {metric: "coverage", label: {en: "cells visited", ko: "방문한 칸"}},
                            {metric: "tv", label: {en: "time in the TV corner", ko: "TV 구석에 있던 시간"}},
                        ],
                    },
                ]}
                scene={({frame, params}) => (
                    <ExplorationScene visits={frame.arrays.visits} bonus={frame.arrays.bonus} path={frame.arrays.path}
                                      noisyTv={params.noisy_tv === true}/>
                )}
            />

            <h2>Implementation</h2>
            <T
                en={<p>
                    Differences from the paper: tables instead of a convolutional policy, one environment instead of 128, no
                    normalization of the observations (they are one-hot vectors), and the error is averaged over the outputs
                    instead of summed.
                </p>}
                ko={<p>
                    논문과 다른 점은 다음과 같다. CNN 정책 대신 표를 쓴다. 환경은 128개가 아니라 하나다. 관측이 one-hot 벡터라 정규화하지
                    않는다. 오차는 출력에 대해 더하지 않고 평균을 낸다.
                </p>}
            />
            <Source section="frontier" slug="rnd" python={python} typescript={typescript}/>

            <h2>References</h2>
            <ul>
                <Ref authors="Y. Burda, H. Edwards, A. Storkey, O. Klimov" title="Exploration by Random Network Distillation"
                     href="https://arxiv.org/abs/1810.12894" venue="2018"/>
                <Ref authors="D. Pathak, P. Agrawal, A. A. Efros, T. Darrell" title="Curiosity-driven Exploration by Self-supervised Prediction"
                     href="https://arxiv.org/abs/1705.05363" venue="ICML 2017"/>
                <Ref authors="Y. Burda, H. Edwards, D. Pathak, A. Storkey, T. Darrell, A. A. Efros" title="Large-Scale Study of Curiosity-Driven Learning"
                     href="https://arxiv.org/abs/1808.04355" venue="2018"/>
                <Ref authors="M. G. Bellemare et al." title="Unifying Count-Based Exploration and Intrinsic Motivation"
                     href="https://arxiv.org/abs/1606.01868" venue="2016"/>
                <Ref authors="A. L. Strehl, M. L. Littman" title="An analysis of model-based Interval Estimation for Markov Decision Processes"
                     href="https://doi.org/10.1016/j.jcss.2007.08.009" venue="Journal of Computer and System Sciences, 2008"/>
                <Ref authors="A. Ecoffet, J. Huizinga, J. Lehman, K. O. Stanley, J. Clune" title="Go-Explore: a New Approach for Hard-Exploration Problems"
                     href="https://arxiv.org/abs/1901.10995" venue="2019"/>
                <Ref authors="A. P. Badia et al." title="Never Give Up: Learning Directed Exploration Strategies"
                     href="https://arxiv.org/abs/2002.06038" venue="ICLR 2020"/>
                <Ref authors="X. Zhang et al." title="Count Counts: Motivating Exploration in LLM Reasoning with Count-based Intrinsic Rewards"
                     href="https://arxiv.org/abs/2510.16614" venue="2025"/>
            </ul>
        </>
    )
}

export default RndPage
