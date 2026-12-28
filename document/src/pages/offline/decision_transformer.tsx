import {T, useTr} from "../../libs/i18n";
import {BlockMath, InlineMath} from "../../components/math/Tex";
import Terms from "../../components/math/Terms";
import Proof from "../../components/Proof";
import Pseudocode from "../../components/Pseudocode";
import Source from "../../components/Source";
import TrainingLab from "../../components/lab/TrainingLab";
import {RequestedReturnScene} from "../../components/lab/scenes_offline";
import python from "../../../../python/rl/offline/decision_transformer.py?raw";
import typescript from "../../libs/rl/algorithms/offline/decision_transformer.ts?raw";

const PSEUDOCODE = `D = fixed set of walks
for every walk in D:  R_t = r_t + r_{t+1} + ... + r_T                          # 1
for each gradient step:
    cut random windows of at most K time steps from the walks                  # 2
    tokens = R_1, s_1, a_1, R_2, s_2, a_2, ...  each plus an embedding of t
    logits = causal transformer(tokens), read at the state tokens              # 3
    one Adam step on the cross-entropy between logits and logged actions

to act:  R = desired return;  s = start
    while the walk is not over:
        a = most likely action given the last K steps, ending with R, s        # 4
        execute a, observe r and s
        R = R - r                                                              # 5`

const ATTENTION = String.raw`\mathrm{Attention}(X) = \mathrm{softmax}\!\left( \frac{(XW_Q)(XW_K)^\top}{\sqrt{d}} + M \right) X W_V, \qquad M_{ij} = \begin{cases} 0 & j \le i \\ -\infty & j > i \end{cases}`
const BAYES = String.raw`P(a \mid s, R) = \frac{\pi_\beta(a \mid s)\, P(R \mid s, a)}{\sum_b \pi_\beta(b \mid s)\, P(R \mid s, b)}`

const DecisionTransformerPage = () => {
    const t = useTr()
    return (
        <>
            <T
                en={<p>
                    A language model predicts the next word from the words before it. Decision Transformer (Chen et al., 2021)
                    treats a trajectory the same way and predicts the next action. It has no value function, no bootstrap, and
                    no policy gradient. To ask for good behaviour, one writes the desired return at the front of the sequence.
                    The model on this page is small enough to train in the browser, and the demo also shows what the approach
                    cannot do.
                </p>}
                ko={<p>
                    언어 모델은 앞의 단어들을 보고 다음 단어를 예측한다. Decision Transformer(Chen et al., 2021)는 trajectory도 같은 식으로
                    다루어 다음 행동을 예측한다. Value function도 bootstrap도 policy gradient도 없다. 좋은 행동을 얻고 싶으면 원하는
                    return을 시퀀스 앞에 적어 준다. 이 페이지의 모델은 브라우저에서 학습할 만큼 작다. 데모에서는 이 방법이 하지 못하는
                    일도 확인한다.
                </p>}
            />

            <h2>{t("Trajectories Conditioned on the Return-to-Go", "Return-to-go를 조건으로 준 trajectory")}</h2>
            <T
                en={<>
                    <p>The first step is to label every time step of the log with the return that followed it:</p>
                    <BlockMath math="\hat R_t = \sum_{t'=t}^{T} r_{t'}, \qquad \tau = \big(\hat R_1, s_1, a_1, \hat R_2, s_2, a_2, \ldots, \hat R_T, s_T, a_T\big)"/>
                    <Terms items={[
                        ["\\hat R_t", <><strong>new term</strong>: return-to-go, the undiscounted sum of the rewards still to come</>],
                        ["r_t, s_t, a_t", "logged reward, state, and action at time t"],
                        ["T", "last time step of the trajectory"],
                        ["\\tau", "sequence of tokens given to the model"],
                    ]}/>
                    <p>A model with parameters <InlineMath math="\theta"/> then learns the logged actions by maximum likelihood:</p>
                    <BlockMath math="L(\theta) = -\,\mathbb{E}_{\tau \sim D}\Big[ \sum_t \log \pi_\theta\big(a_t \mid \hat R_{t-K+1:t},\, s_{t-K+1:t},\, a_{t-K+1:t-1}\big) \Big]"/>
                    <Terms items={[
                        ["\\pi_\\theta", "distribution over actions produced by the model"],
                        ["K", <><strong>new term</strong>: context length, the number of time steps the model sees</>],
                        ["\\hat R_{t-K+1:t}", "returns-to-go of the last K steps; states and actions are written the same way"],
                        ["D", "fixed dataset"],
                    ]}/>
                    <p>
                        Without <InlineMath math="\hat R"/> this is behavior cloning conditioned on the history. The return tells apart the
                        logs that behaviour cloning would mix. A step taken on the way to a dead end carries a low number, a step
                        on the way to the goal a high one.
                    </p>
                </>}
                ko={<>
                    <p>먼저 기록의 모든 시각에 그 뒤로 받은 return을 적는다.</p>
                    <BlockMath math="\hat R_t = \sum_{t'=t}^{T} r_{t'}, \qquad \tau = \big(\hat R_1, s_1, a_1, \hat R_2, s_2, a_2, \ldots, \hat R_T, s_T, a_T\big)"/>
                    <Terms items={[
                        ["\\hat R_t", <><strong>새로 추가된 항</strong>. return-to-go. 앞으로 받을 보상을 discount 없이 더한 값</>],
                        ["r_t, s_t, a_t", "시각 t에 기록된 보상, 상태, 행동"],
                        ["T", "trajectory의 마지막 시각"],
                        ["\\tau", "모델에 넣는 token 시퀀스"],
                    ]}/>
                    <p>그다음 파라미터가 <InlineMath math="\theta"/>인 모델이 기록된 행동을 maximum likelihood로 배운다.</p>
                    <BlockMath math="L(\theta) = -\,\mathbb{E}_{\tau \sim D}\Big[ \sum_t \log \pi_\theta\big(a_t \mid \hat R_{t-K+1:t},\, s_{t-K+1:t},\, a_{t-K+1:t-1}\big) \Big]"/>
                    <Terms items={[
                        ["\\pi_\\theta", "모델이 내놓는 행동의 확률분포"],
                        ["K", <><strong>새로 추가된 항</strong>. context 길이. 모델이 보는 시간 스텝 수</>],
                        ["\\hat R_{t-K+1:t}", "최근 K스텝의 return-to-go. 상태와 행동도 같은 방식으로 적었다"],
                        ["D", "고정된 데이터"],
                    ]}/>
                    <p>
                        <InlineMath math="\hat R"/>를 빼면 과거를 기억하는 behavior cloning이다. Behavior cloning이 뒤섞어 버리는 기록들을
                        return이 구별해 준다. 막다른 곳으로 가던 스텝에는 낮은 수가, 목표로 가던 스텝에는 높은 수가 붙어 있다.
                    </p>
                </>}
            />
            <T
                en={<>
                    <p>
                        <strong>One logged walk.</strong> Suppose a walk takes three moves at a cost of 1 each, and the third
                        move also ends in the dead end, which costs another 30. The rewards are −1, −1, −31. Adding from the
                        back gives <InlineMath math="\hat R_3 = -31"/>, <InlineMath math="\hat R_2 = -32"/>,{" "}
                        <InlineMath math="\hat R_1 = -33"/>, and the sequence is{" "}
                        <InlineMath math="(-33, s_1, a_1, -32, s_2, a_2, -31, s_3, a_3)"/>. It contributes three classification
                        examples, one per action. The same state also occurs in other walks with other labels, for example in a
                        successful one with <InlineMath math="-9"/>. The network therefore sees which action followed for each
                        pair of a state and a return.
                    </p>
                    <p>
                        <strong>At test time</strong> the return is an input chosen by the user. If −13 is requested at the
                        start and the first move costs 1, the second input is −12. After eleven further moves it is −1, and one
                        move remains. The request counts down like the labels in the data, so the model stays in the region it
                        was trained on as long as the environment follows the request. If the first move costs 5 instead of 1,
                        the next request is −8, which is more than can still be reached, and the model must act on a combination
                        that may be absent from the data.
                    </p>
                    <p>
                        The conditional distribution above differs from imitation of the best walks. Chen et al. compare it with
                        behavior cloning on the top X% of the trajectories by return. That method discards most of the data.
                        Decision Transformer trains on all of it, and the label tells the model how good each walk was.
                    </p>
                    <p>
                        For continuous actions the output is a vector and the loss is the mean squared error, which corresponds
                        to a Gaussian policy with fixed variance.
                    </p>
                </>}
                ko={<>
                    <p>
                        <strong>기록 하나의 예.</strong> 어떤 걸음이 세 번 움직이고 한 번에 1씩 잃었는데, 세 번째에 막다른 곳에 들어가 30을 더 잃었다고 하자. 보상은 −1, −1,
                        −31이다. 뒤에서부터 더하면 <InlineMath math="\hat R_3 = -31"/>, <InlineMath math="\hat R_2 = -32"/>,{" "}
                        <InlineMath math="\hat R_1 = -33"/>이고 시퀀스는{" "}
                        <InlineMath math="(-33, s_1, a_1, -32, s_2, a_2, -31, s_3, a_3)"/>이다. 행동마다 하나씩 분류 문제 세 개가 생긴다. 같은 상태가 다른
                        걸음에서는 다른 return과 함께 나온다. 예를 들어 성공한 걸음에서는 <InlineMath math="-9"/>와 함께 나온다. 그래서 신경망은 상태와 return의 쌍마다 어떤
                        행동이 이어졌는지를 보게 된다.
                    </p>
                    <p>
                        <strong>실행할 때</strong> return은 사용자가 정하는 입력이다. 출발점에서 −13을 요청하고 첫 이동에 1을 잃으면 두 번째 입력은 −12다. 열한 번 더 움직이면
                        −1이 되고 한 번이 남는다. 요청이 데이터의 return처럼 줄어들므로, 환경이 요청대로 움직이는 동안에는 입력이 학습한 범위 안에 머문다. 첫 이동에서 1이 아니라 5를 잃으면 다음
                        요청은 −8이 된다. 앞으로 얻을 수 있는 값보다 큰 요청이고, 모델은 데이터에 없을 수도 있는 조합에서 행동해야 한다.
                    </p>
                    <p>
                        위의 조건부 확률분포를 배우는 것은 좋은 걸음만 골라 흉내 내는 것과 다르다. Chen et al.은 return이 상위 X%인 trajectory만 쓰는 behavior cloning과
                        비교한다. 이 방법은 데이터를 대부분 버린다. Decision Transformer는 모든 데이터로 학습하고, 각 걸음이 얼마나 좋았는지는 return으로 알려 준다.
                    </p>
                    <p>
                        연속 행동이면 출력은 벡터이고 손실은 평균 제곱 오차다. 분산이 고정된 Gaussian 정책에 해당한다.
                    </p>
                </>}
            />

            <h2>{t("Causal Self-Attention", "Causal self-attention")}</h2>
            <T
                en={<>
                    <p>
                        Each return, state, and action becomes one vector, plus a learned vector for its time step. Three
                        kinds of token make <InlineMath math="3K - 1"/> rows, since the last action is still unknown. One layer
                        lets every token collect information from the tokens before it:
                    </p>
                    <BlockMath math={ATTENTION}/>
                    <Terms items={[
                        ["X", "matrix with one token per row"],
                        ["W_Q, W_K, W_V", "learned matrices for queries, keys, and values"],
                        ["d", "width of a token; the root keeps the scores in a range where the softmax still has a gradient"],
                        ["M", <><strong>new term</strong>: causal mask. It gives later tokens the weight 0</>],
                        ["i, j", "position of the token that reads and of the token that is read"],
                    ]}/>
                    <p>
                        A learned matrix and a residual connection follow, then a small MLP with another residual connection. Two
                        such blocks are stacked here. The mask matters for training: the logged action{" "}
                        <InlineMath math="a_t"/> sits right behind <InlineMath math="s_t"/>. Without the mask, the model would
                        copy the answer.
                    </p>
                </>}
                ko={<>
                    <p>
                        Return, 상태, 행동을 각각 벡터 하나로 바꾸고 시각마다 배우는 벡터를 더한다. Token이 세 종류이고 마지막 행동은 아직
                        모르므로 행은 <InlineMath math="3K - 1"/>개다. 한 layer에서 각 token은 자기보다 앞에 있는 token들의 정보를 모은다.
                    </p>
                    <BlockMath math={ATTENTION}/>
                    <Terms items={[
                        ["X", "한 행에 token 하나가 들어 있는 행렬"],
                        ["W_Q, W_K, W_V", "query, key, value를 만드는 학습 가능한 행렬"],
                        ["d", "token 벡터의 크기. 제곱근으로 나누면 점수가 너무 커져 softmax의 기울기가 사라지는 일을 막는다"],
                        ["M", <><strong>새로 추가된 항</strong>. causal mask. 뒤에 오는 token의 가중치를 0으로 만든다</>],
                        ["i, j", "읽는 token과 읽히는 token의 위치"],
                    ]}/>
                    <p>
                        여기에 학습 가능한 행렬과 residual connection이 붙고, 작은 MLP와 residual connection이 한 번 더 이어진다. 이 페이지의
                        모델은 이런 블록을 두 개 쌓았다. Mask는 학습할 때 꼭 필요하다. 기록된 행동 <InlineMath math="a_t"/>가{" "}
                        <InlineMath math="s_t"/> 바로 뒤에 있어서, mask가 없으면 모델이 정답을 그대로 출력한다.
                    </p>
                </>}
            />
            <T
                en={<>
                    <p>
                        <strong>The mask and the scale with numbers.</strong> Let the scores of one query with three tokens be
                        2, 1 and 0. Without a mask the weights are <InlineMath math="e^2, e^1, e^0"/> divided by their sum, that
                        is 0.665, 0.245 and 0.090. If the query belongs to the second token, the third score becomes{" "}
                        <InlineMath math="-\infty"/> and the weights are 0.731, 0.269 and 0. The third token has no influence on
                        this output, and changing it changes no earlier prediction. A single pass over a window can therefore
                        train all of its actions at once.
                    </p>
                    <p>
                        The factor <InlineMath math="1/\sqrt d"/> keeps the scores in a useful range. If the{" "}
                        <InlineMath math="d"/> components of a query and a key are independent with mean 0 and variance 1, their
                        inner product has variance <InlineMath math="d"/>. For <InlineMath math="d = 32"/> its standard
                        deviation is 5.7, and a difference of that size gives one token a weight of 0.997 against the other. The
                        softmax would then have almost no gradient. Dividing by <InlineMath math="\sqrt d"/> restores variance
                        1.
                    </p>
                </>}
                ko={<>
                    <p>
                        <strong>Mask와 크기 조절의 예.</strong> Query 하나가 token 세 개에 준 점수가 2, 1, 0이라고 하자. Mask가 없으면 가중치는{" "}
                        <InlineMath math="e^2, e^1, e^0"/>을 합으로 나눈 0.665, 0.245, 0.090이다. 이 query가 두 번째 token의 것이라면 세 번째 점수가{" "}
                        <InlineMath math="-\infty"/>가 되어 가중치는 0.731, 0.269, 0이다. 세 번째 token은 이 출력에 영향을 주지 못하고, 그 token을 바꿔도 앞의
                        예측은 달라지지 않는다. 그래서 window를 한 번 통과시키면 그 안의 모든 행동을 한꺼번에 학습할 수 있다.
                    </p>
                    <p>
                        <InlineMath math="1/\sqrt d"/>는 점수를 알맞은 범위에 두기 위한 것이다. Query와 key의 성분 <InlineMath math="d"/>개가 독립이고 평균
                        0, 분산 1이면 내적의 분산은 <InlineMath math="d"/>다. <InlineMath math="d = 32"/>이면 표준편차가 5.7이고, 점수 차이가 이 정도이면 두
                        token 가운데 한쪽의 가중치가 0.997이 된다. 그러면 softmax의 기울기가 거의 0이다. <InlineMath math="\sqrt d"/>로 나누면 분산이 다시 1이 된다.
                    </p>
                </>}
            />

            <h2>{t("Combining Parts of Different Trajectories", "서로 다른 trajectory의 연결")}</h2>
            <T
                en={<p>
                    The bootstrap of a value function joins trajectories. A return label does not. Take two logs that share
                    the state <InlineMath math="m"/>:
                </p>}
                ko={<p>
                    Value function의 bootstrap은 서로 다른 trajectory를 이어 준다. Return을 적어 두는 것으로는 그렇게 되지 않는다. 상태{" "}
                    <InlineMath math="m"/>을 함께 지나는 기록 두 개를 보자.
                </p>}
            />
            <div className="overflow-x-auto">
                <table>
                    <thead><tr><th>{t("Log", "기록")}</th><th>{t("Path", "경로")}</th><th>{t("Reward", "보상")}</th><th>{t("Label at the first state", "첫 상태의 return")}</th><th><T en={<>Label at <InlineMath math="m"/></>} ko={<><InlineMath math="m"/>의 return</>}/></th></tr></thead>
                    <tbody>
                    <tr>
                        <td>1</td>
                        <td><T en={<><InlineMath math="s \to m \to"/> dead end</>} ko={<><InlineMath math="s \to m \to"/> 막다른 곳</>}/></td>
                        <td>0</td>
                        <td>0</td>
                        <td>{t("0 (right)", "0 (오른쪽)")}</td>
                    </tr>
                    <tr>
                        <td>2</td>
                        <td><T en={<><InlineMath math="x \to m \to"/> goal</>} ko={<><InlineMath math="x \to m \to"/> 목표</>}/></td>
                        <td>1</td>
                        <td>1</td>
                        <td>{t("1 (up)", "1 (위)")}</td>
                    </tr>
                    </tbody>
                </table>
            </div>
            <T
                en={<>
                    <p>
                        The best path from <InlineMath math="s"/> goes through <InlineMath math="m"/> to the goal. Q-learning
                        finds it from these logs: <InlineMath math="Q(m, \text{up}) = 1"/> gives{" "}
                        <InlineMath math="Q(s, \text{to } m) = \gamma"/>. In the labels the state <InlineMath math="s"/> occurs
                        only with the return 0. A request of 1 at <InlineMath math="s"/> is an input the model has never seen,
                        and nothing in the training defines its answer.
                    </p>
                    <p>
                        If the network happens to move to <InlineMath math="m"/> anyway, the context decides what follows. A
                        model that sees only the current step receives <InlineMath math="(1, m)"/>, which is in the data, and
                        goes up. A model with a longer context receives <InlineMath math="(1, s, a, 1, m)"/>, a sequence that no
                        log contains. A successful combination thus depends on how the network generalizes and is not produced
                        by the objective. Chen et al. do report such cases in a shortest-path problem on a graph. For the demo
                        of this page we removed the logs of the short way and trained with a context of 1 and of 6, with five
                        seeds each. In all ten runs the model that was asked for −13 walked the long way and obtained −19.
                    </p>
                </>}
                ko={<>
                    <p>
                        <InlineMath math="s"/>에서 가장 좋은 길은 <InlineMath math="m"/>을 지나 목표로 가는 것이다. Q-learning은 이 기록에서 그 길을 찾는다.{" "}
                        <InlineMath math="Q(m, \text{up}) = 1"/>이므로 <InlineMath math="Q(s, \text{to } m) = \gamma"/>가 된다.
                        Return을 적어 둔 데이터에서 상태 <InlineMath math="s"/>는 return 0과만 함께 나온다. <InlineMath math="s"/>에서 1을 요청하면 모델이 본
                        적 없는 입력이 되고, 어떻게 답해야 하는지는 학습에서 정해지지 않는다.
                    </p>
                    <p>
                        신경망이 그래도 <InlineMath math="m"/>으로 움직였다면 그다음은 context에 달려 있다. 현재 스텝만 보는 모델은 데이터에 있는 입력{" "}
                        <InlineMath math="(1, m)"/>을 받으므로 위로 간다. Context가 더 긴 모델은 <InlineMath math="(1, s, a, 1, m)"/>을 받는데, 이런
                        시퀀스는 어느 기록에도 없다. 따라서 연결에 성공하느냐는 신경망의 generalization에 달려 있고, objective가 만들어 내는 결과가 아니다. Chen et al.은 그래프의
                        최단 경로 문제에서 이런 연결이 나타났다고 보고한다. 이 페이지의 데모에서는 짧은 길의 기록을 빼고 context를 1과 6으로 두어 seed 다섯 개씩 학습해 보았다. 열 번 모두
                        −13을 요청받은 모델이 먼 길로 가서 −19를 얻었다.
                    </p>
                </>}
            />

            <h2>{t("Stochastic Outcomes", "Stochastic한 결과")}</h2>
            <T
                en={<p>
                    The label is the return that happened, not the expected one. Let a single decision offer two actions,
                    each taken in half of the logs. Action A pays 10 or 0 with probability <InlineMath math="\tfrac12"/>{" "}
                    each, action B always pays 6. For each request Bayes' rule gives the policy, and the policy gives
                    the mean return that is obtained:
                </p>}
                ko={<p>
                    적어 둔 return은 실제로 나온 값이고 기댓값이 아니다. 한 번의 결정에서 두 행동 가운데 하나를 고르고, 기록에는 두 행동이 절반씩 들어 있다고 하자. 행동 A는 각각 1/2의
                    확률로 10이나 0을 주고, 행동 B는 언제나 6을 준다. 요청한 return마다 Bayes 정리로 정책을 구하고, 그 정책으로 실제로 얻는 평균 return을 계산할 수 있다.
                </p>}
            />
            <div className="overflow-x-auto">
                <table>
                    <thead><tr><th>{t("Requested return", "요청한 return")}</th><th><InlineMath math="P(A \mid R)"/></th><th>{t("Mean return obtained", "실제로 얻는 평균 return")}</th></tr></thead>
                    <tbody>
                    <tr><td>10</td><td><InlineMath math="\frac{0.5 \cdot 0.5}{0.5 \cdot 0.5 + 0.5 \cdot 0} = 1"/></td><td>5</td></tr>
                    <tr><td>6</td><td><InlineMath math="\frac{0.5 \cdot 0}{0.5 \cdot 0 + 0.5 \cdot 1} = 0"/></td><td>6</td></tr>
                    <tr><td>0</td><td><InlineMath math="\frac{0.5 \cdot 0.5}{0.5 \cdot 0.5 + 0.5 \cdot 0} = 1"/></td><td>5</td></tr>
                    <tr>
                        <td>8</td>
                        <td><T en={<><InlineMath math="0/0"/>, not defined</>} ko={<><InlineMath math="0/0"/>. 정의되지 않음</>}/></td>
                        <td>{t("Depends on the network", "신경망에 따라 다름")}</td>
                    </tr>
                    </tbody>
                </table>
            </div>
            <T
                en={<>
                    <p>
                        Asking for more gives less. A request of 10 is a statement about luck, and the model answers with the
                        action that was lucky. The requests 10 and 0 even produce the same policy. More data do not help,
                        because the conditional distribution is already exact here. Expected values, as learned by Q-learning,
                        order the actions correctly.
                    </p>
                    <p>
                        The method is therefore suited to environments that are close to deterministic, and to data in which
                        good returns occur together with the start states of interest. Brandfonbrener et al. (2022) prove
                        guarantees under assumptions of this kind and show that they are stronger than those of dynamic
                        programming. Paster et al. (2022) replace the observed return by a statistic that does not depend on the
                        randomness of the environment.
                    </p>
                </>}
                ko={<>
                    <p>
                        더 많이 요청했는데 더 적게 얻는다. 10이라는 요청에는 운이 좋았다는 조건이 들어 있고, 모델은 운이 좋았던 행동으로 답한다. 10과 0을 요청하면 정책까지 똑같다. 여기서는 조건부
                        확률분포가 이미 정확하므로 데이터를 늘려도 달라지지 않는다. Q-learning처럼 기댓값을 배우면 행동의 순서를 올바르게 매긴다.
                    </p>
                    <p>
                        따라서 이 방법은 deterministic에 가까운 환경에, 그리고 관심 있는 출발 상태에서 좋은 return이 실제로 나온 데이터에 알맞다. Brandfonbrener et
                        al.(2022)은 이런 가정에서 성립하는 보장을 증명하고, 그 가정이 dynamic programming에 필요한 가정보다 강하다는 것을 보였다. Paster et al.(2022)은
                        관측한 return 대신 환경의 무작위성에 의존하지 않는 통계량을 쓴다.
                    </p>
                </>}
            />

            <h2>{t("Properties and Complexity", "성질과 복잡도")}</h2>
            <T
                en={<ul>
                    <li><strong>No bootstrap.</strong> Training is supervised classification, so values cannot diverge as in
                        offline Q-learning.</li>
                    <li><strong>No stitching by design.</strong> The model learns which actions went together with which returns.
                        If no log goes from S to G in 13 moves, the pair (S, −13) is outside the data. Nothing in the loss
                        combines the start of one walk with the end of another, as the Bellman equation does in IQL.</li>
                    <li><strong>Sensitive to stochastic outcomes.</strong> In a stochastic environment a high return can come from a good action or
                        from chance. The proof below gives an example in which conditioning on the best return selects the worse
                        action (see also Paster et al., 2022, and Brandfonbrener et al., 2022).</li>
                    <li><strong>The target has to be chosen.</strong> The user must know which returns are possible. For a number
                        far outside the data, the behaviour is undefined.</li>
                    <li><strong>Cost</strong>: attention takes <InlineMath math="O(K^2 d)"/> time per layer and window, plus{" "}
                        <InlineMath math="O(K d^2)"/> for the matrices.</li>
                </ul>}
                ko={<ul>
                    <li><strong>Bootstrap이 없다.</strong> 학습은 supervised classification이므로 offline Q-learning처럼 값이 발산하지 않는다.</li>
                    <li><strong>구조상 stitching을 하지 않는다.</strong> 모델은 어떤 행동이 어떤 return과 함께 나왔는지를 배운다. S에서 G까지
                        13번에 간 기록이 없다면 (S, −13)이라는 조합은 데이터 밖이다. IQL에서는 Bellman equation이 한 걸음의 앞부분과 다른
                        걸음의 뒷부분을 이어 주는데, 여기의 손실에는 그런 역할을 하는 항이 없다.</li>
                    <li><strong>Stochastic한 결과에 취약하다.</strong> Stochastic한 환경에서 높은 return은 좋은 행동 덕분일 수도 있고 우연일 수도 있다. 아래
                        증명은 가장 높은 return을 조건으로 줬을 때 더 나쁜 행동을 고르는 예를 보인다(Paster et al., 2022와 Brandfonbrener et al.,
                        2022도 참고).</li>
                    <li><strong>목표 return을 사람이 정해야 한다.</strong> 어떤 return이 가능한지 알고 있어야 한다. 데이터에서 멀리 벗어난 수를
                        주면 어떻게 행동할지 알 수 없다.</li>
                    <li><strong>비용</strong>: attention은 층과 window마다 <InlineMath math="O(K^2 d)"/>, 행렬 곱은{" "}
                        <InlineMath math="O(K d^2)"/>이 든다.</li>
                </ul>}
            />
            <h3>{t("Choosing the request and the context", "요청할 return과 context의 선택")}</h3>
            <T
                en={<>
                    <p>
                        The request should be a return that occurs in the data for similar start states, or slightly more. Chen
                        et al. use one or five times the largest return of the data set for the Atari games and values derived
                        from expert returns for the continuous tasks. They observe that the obtained return follows the request
                        over a wide range, and that a request above the largest logged return sometimes leads to a better
                        result. This is extrapolation of the network, and it has to be tested in the environment. Several
                        requests can be evaluated with one trained model, which is an advantage over methods that need a new
                        training run for every setting.
                    </p>
                    <p>
                        The context length <InlineMath math="K"/> matters when a single state does not identify the situation.
                        The paper uses 30 steps for most Atari games and 20 for most of the continuous tasks. In a fully
                        observed Markov problem one step contains all information about the future. A longer context can still
                        help, because the past shows which kind of behaviour the logged walk belongs to.
                    </p>
                </>}
                ko={<>
                    <p>
                        요청할 return은 비슷한 출발 상태에서 데이터에 실제로 나온 값이거나 그보다 조금 큰 값이어야 한다. Chen et al.은 Atari 게임에는 데이터 최대 return의 1배나
                        5배를, 연속 제어 과제에는 expert의 return을 기준으로 정한 값을 쓴다. 이들은 넓은 범위에서 실제 return이 요청을 따라가며, 데이터의 최대 return보다 큰 값을
                        요청했을 때 결과가 더 좋아지는 경우도 있다고 보고한다. 이것은 신경망의 extrapolation이므로 환경에서 확인해야 한다. 학습한 모델 하나로 여러 요청을 시험할 수 있다는 점은,
                        설정마다 다시 학습해야 하는 방법에 비해 편리하다.
                    </p>
                    <p>
                        Context 길이 <InlineMath math="K"/>는 상태 하나로 상황을 구별할 수 없을 때 영향을 준다. 논문은 대부분의 Atari 게임에 30스텝, 대부분의 연속 제어 과제에
                        20스텝을 쓴다. 완전히 관측되는 Markov 문제에서는 한 스텝에 앞날에 대한 정보가 모두 들어 있다. 그래도 긴 context가 도움이 될 수 있다. 지나온 기록을 보면 지금의 걸음이
                        어떤 종류의 행동 방식에서 나왔는지 알 수 있기 때문이다.
                    </p>
                </>}
            />

            <h2>{t("The Algorithm", "알고리즘")}</h2>
            <T
                en={<p>
                    Training is ordinary sequence modelling. The return enters again at test time, as a request. Compared with the
                    paper, the model here is tiny (width 32, two blocks, one attention head) and leaves out layer normalization
                    and dropout.
                </p>}
                ko={<p>
                    학습은 평범한 시퀀스 모델링이다. Return은 실행할 때 다시 쓰이는데, 이때는 원하는 값을 적는다. 원 논문에 비하면 모델이 아주
                    작고(폭 32, 블록 두 개, attention head 하나) layer normalization과 dropout은 뺐다.
                </p>}
            />
            <Pseudocode code={PSEUDOCODE}/>
            <T
                en={<ol>
                    <li>Sum the future rewards without a discount factor. Then subtracting a reward gives exactly the next entry.</li>
                    <li>Windows start anywhere, so the model also learns to act in the middle of a walk. Time embeddings use the
                        true time step of the walk, not the position in the window.</li>
                    <li>Read the prediction at the state token, which sees the return and the state but not the action. Reading it at
                        the action token is a common off-by-one error: the loss drops to zero and the policy is useless.</li>
                    <li>At test time the model sees its own past actions and the requested return.</li>
                    <li>Lower the request by the reward received. Forgetting this step asks for the full return again at every
                        state.</li>
                </ol>}
                ko={<ol>
                    <li>앞으로 받을 보상을 discount factor 없이 더한다. 그래야 보상을 빼면 정확히 다음 값이 된다.</li>
                    <li>Window는 아무 데서나 시작한다. 그래서 걸음 중간에서 행동하는 법도 배운다. 시각 벡터는 window 안의 위치가 아니라 걸음의
                        실제 시각으로 고른다.</li>
                    <li>예측은 상태 token에서 읽는다. 이 token은 return과 상태를 보지만 행동은 보지 못한다. 행동 token에서 읽는 한 칸 밀림
                        버그가 흔하다. 손실은 0으로 떨어지지만 정책은 쓸모가 없다.</li>
                    <li>실행할 때 모델은 자기가 한 행동과 요청받은 return을 본다.</li>
                    <li>받은 보상만큼 요청을 줄인다. 이 단계를 빠뜨리면 어느 상태에서나 처음의 return을 다시 요구하게 된다.</li>
                </ol>}
            />

            <Proof title={t("What conditioning on the return learns", "Return을 조건으로 주면 배우는 것")}>
                <T
                    en={<>
                        <p>
                            Assume unlimited data from one behaviour policy, a model that fits the data exactly, and a context of
                            one step.
                        </p>
                        <p><strong>Step 1.</strong> Maximum likelihood recovers the conditional distribution in the data. By the rule
                            of Bayes it is</p>
                        <BlockMath math={BAYES}/>
                        <Terms items={[
                            ["P(a \\mid s, R)", "policy learned for the requested return R"],
                            ["\\pi_\\beta(a \\mid s)", "behaviour policy"],
                            ["P(R \\mid s, a)", "probability that the logs reach the return R after a in s, continuing with the behaviour policy"],
                            ["b", "index over all actions"],
                        ]}/>
                        <p>
                            <strong>Step 2, deterministic case.</strong> Let environment and behaviour policy after{" "}
                            <InlineMath math="s"/> be deterministic, and let R be the largest return logged from{" "}
                            <InlineMath math="s"/>. Then <InlineMath math="P(R \mid s, a)"/> is 1 for the actions that lead to R and 0
                            for all others. The learned policy picks an action that led to the best logged return. It can be no better
                            than that log.
                        </p>
                        <p>
                            <strong>Step 3, stochastic case.</strong> Let action A pay 10 or 0 with probability one half each, and
                            action B always 6. Request 10:
                        </p>
                        <BlockMath math="P(A \mid s, R = 10) = \frac{\pi_\beta(A)\cdot \tfrac12}{\pi_\beta(A) \cdot \tfrac12 + \pi_\beta(B) \cdot 0} = 1, \qquad \mathbb{E}[R \mid A] = 5 < 6 = \mathbb{E}[R \mid B]"/>
                        <Terms items={[
                            ["A, B", "risky and safe action"],
                            ["\\pi_\\beta", "behaviour policy, positive for both actions"],
                            ["\\mathbb{E}[R \\mid A]", "average return of the action"],
                        ]}/>
                        <p>
                            The model always chooses A, whatever the size of the dataset, and gets 5 on average where 6 was available.
                            In the demo the environment is deterministic, so this failure does not occur there.{" "}
                            <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                    ko={<>
                        <p>
                            Behaviour policy 하나에서 얻은 데이터가 무한히 많고, 모델이 데이터에 정확히 맞으며, context가 한 스텝이라고
                            가정한다.
                        </p>
                        <p><strong>1단계.</strong> Maximum likelihood는 데이터의 조건부 확률분포를 찾아낸다. Bayes 정리로 쓰면 다음과 같다.</p>
                        <BlockMath math={BAYES}/>
                        <Terms items={[
                            ["P(a \\mid s, R)", "return R을 요청했을 때의 학습된 정책"],
                            ["\\pi_\\beta(a \\mid s)", "behaviour policy"],
                            ["P(R \\mid s, a)", "s에서 a를 한 뒤 behaviour policy를 따랐을 때 return이 R일 확률"],
                            ["b", "모든 행동을 훑는 첨자"],
                        ]}/>
                        <p>
                            <strong>2단계, deterministic한 경우.</strong> <InlineMath math="s"/> 이후로 환경과 behaviour policy가 모두
                            deterministic하고, R이 <InlineMath math="s"/>에서 기록된 가장 큰 return이라고 하자. 그러면{" "}
                            <InlineMath math="P(R \mid s, a)"/>는 R로 이어지는 행동에서 1이고 나머지에서 0이다. 학습된 정책은 기록된 최고의
                            return으로 이어진 행동을 고른다. 그 기록보다 나을 수는 없다.
                        </p>
                        <p>
                            <strong>3단계, stochastic한 경우.</strong> 행동 A는 절반의 확률로 10을 주고 나머지 절반은 0을 준다. 행동 B는 늘
                            6을 준다. 이때 return 10을 조건으로 주면 다음과 같다.
                        </p>
                        <BlockMath math="P(A \mid s, R = 10) = \frac{\pi_\beta(A)\cdot \tfrac12}{\pi_\beta(A) \cdot \tfrac12 + \pi_\beta(B) \cdot 0} = 1, \qquad \mathbb{E}[R \mid A] = 5 < 6 = \mathbb{E}[R \mid B]"/>
                        <Terms items={[
                            ["A, B", "위험한 행동과 안전한 행동"],
                            ["\\pi_\\beta", "behaviour policy. 두 행동 모두 확률이 0보다 크다"],
                            ["\\mathbb{E}[R \\mid A]", "그 행동의 평균 return"],
                        ]}/>
                        <p>
                            데이터가 아무리 많아도 모델은 늘 A를 고르고, 6을 받을 수 있는 곳에서 평균 5를 받는다. 데모의 환경은
                            deterministic해서 이런 실패가 일어나지 않는다. <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                />
            </Proof>

            <h2>Demo</h2>
            <T
                en={<>
                    <p>
                        The map is the crossing from the IQL page. Every move costs 1, and the dead end X costs another 30.
                        The dataset mixes the short way (return −13), the long way (−19), the dead end (−41), and walks that start
                        at the far left, with one random move in ten. One model is asked for each of the three returns, and the
                        figure draws the walk it produces. The bars show how strongly the last state token attends to each token
                        before it.
                    </p>
                    <p>
                        By the end the model delivers what was requested, including the bad result. Turn <code>condition</code> off
                        and all three requests give the same walk. Turn <code>shortcut</code> off to remove the
                        logs of the short way. All of its cells are still covered by other walks, and IQL finds it from such data.
                        Decision Transformer does not produce it when asked for −13, and takes the long way instead.
                    </p>
                </>}
                ko={<>
                    <p>
                        지도는 IQL 페이지의 교차로와 같다. 한 번 움직일 때마다 1을 잃고, 막다른 곳 X에 들어가면 30을 더 잃는다. 데이터에는
                        짧은 길(return −13), 먼 길(−19), 막다른 곳(−41), 왼쪽 끝에서 출발한 걸음이 섞여 있고, 열 번에 한 번은 무작위로 움직인다.
                        모델 하나에 세 가지 return을 각각 요청하고, 그때 나온 걸음을 그림에 그린다. 막대는 마지막 상태 token이 앞의 token들에 주는
                        attention 가중치다.
                    </p>
                    <p>
                        학습이 끝나면 모델은 나쁜 결과까지 포함해 요청받은 대로 움직인다. <code>condition</code>을 끄면 무엇을 요청하든 같은 길로
                        간다. <code>shortcut</code>을 끄면 짧은 길을 간 기록이 빠진다. 그 길의 칸들은 여전히 다른 걸음들이 지나가고, IQL은 그런
                        데이터에서 짧은 길을 찾아낸다. Decision Transformer는 −13을 요청해도 먼 길로 간다.
                    </p>
                </>}
            />
            <TrainingLab
                slug="decision_transformer"
                label={t("Asking one model for three returns", "모델 하나에 세 가지 return 요청하기")}
                xLabel={{en: "gradient steps", ko: "gradient step"}}
                controls={[
                    {name: "shortcut", values: [true, false]},
                    {name: "condition", values: [true, false]},
                    {name: "context", values: [1, 6, 12]},
                ]}
                charts={[
                    {
                        title: {en: "Return obtained for each request", ko: "요청마다 실제로 받은 return"}, yRange: [-75, 0],
                        series: [
                            {metric: "return_short", label: {en: "asked for −13", ko: "−13 요청"}},
                            {metric: "return_long", label: {en: "asked for −19", ko: "−19 요청"}},
                            {metric: "return_dead", label: {en: "asked for −41", ko: "−41 요청"}},
                        ],
                    },
                    {
                        title: {en: "Cross-entropy on logged actions", ko: "기록된 행동의 cross-entropy"}, smooth: 5,
                        series: [{metric: "loss", label: {en: "loss", ko: "손실"}}],
                    },
                ]}
                scene={(props) => <RequestedReturnScene {...props}/>}
            />

            <h2>Implementation</h2>
            <Source section="offline" slug="decision_transformer" python={python} typescript={typescript}/>

            <h2>References</h2>
            <ul>
                <li>
                    L. Chen et al.,{" "}
                    <a href="https://arxiv.org/abs/2106.01345" target="_blank" rel="noopener noreferrer">
                        <em>Decision Transformer: Reinforcement Learning via Sequence Modeling</em></a>, NeurIPS 2021.
                </li>
                <li>
                    A. Vaswani et al.,{" "}
                    <a href="https://arxiv.org/abs/1706.03762" target="_blank" rel="noopener noreferrer">
                        <em>Attention Is All You Need</em></a>, NeurIPS 2017.
                </li>
                <li>
                    D. Brandfonbrener, A. Bietti, J. Buckman, R. Laroche, J. Bruna,{" "}
                    <a href="https://arxiv.org/abs/2206.01079" target="_blank" rel="noopener noreferrer">
                        <em>When does return-conditioned supervised learning work for offline reinforcement learning?</em></a>, 2022.
                </li>
                <li>
                    K. Paster, S. McIlraith, J. Ba,{" "}
                    <a href="https://arxiv.org/abs/2205.15967" target="_blank" rel="noopener noreferrer">
                        <em>You Can't Count on Luck: Why Decision Transformers and RvS Fail in Stochastic Environments</em></a>, 2022.
                </li>
            </ul>
        </>
    )
}

export default DecisionTransformerPage
