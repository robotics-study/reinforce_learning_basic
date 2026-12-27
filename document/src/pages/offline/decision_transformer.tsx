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
                    다루어 다음 행동을 예측한다. value function도 bootstrap도 policy gradient도 없다. 좋은 행동을 얻고 싶으면 원하는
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
                        <InlineMath math="\hat R"/>를 빼면 과거를 기억하는 behavior cloning이다. behavior cloning이 뒤섞어 버리는 기록들을
                        return이 구별해 준다. 막다른 곳으로 가던 스텝에는 낮은 수가, 목표로 가던 스텝에는 높은 수가 붙어 있다.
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
                        return, 상태, 행동을 각각 벡터 하나로 바꾸고 시각마다 배우는 벡터를 더한다. token이 세 종류이고 마지막 행동은 아직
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
                        모델은 이런 블록을 두 개 쌓았다. mask는 학습할 때 꼭 필요하다. 기록된 행동 <InlineMath math="a_t"/>가{" "}
                        <InlineMath math="s_t"/> 바로 뒤에 있어서, mask가 없으면 모델이 정답을 그대로 출력한다.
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
                    <li><strong>bootstrap이 없다.</strong> 학습은 supervised classification이므로 offline Q-learning처럼 값이 발산하지 않는다.</li>
                    <li><strong>구조상 stitching을 하지 않는다.</strong> 모델은 어떤 행동이 어떤 return과 함께 나왔는지를 배운다. S에서 G까지
                        13번에 간 기록이 없다면 (S, −13)이라는 조합은 데이터 밖이다. IQL에서는 Bellman equation이 한 걸음의 앞부분과 다른
                        걸음의 뒷부분을 이어 주는데, 여기의 손실에는 그런 역할을 하는 항이 없다.</li>
                    <li><strong>stochastic한 결과에 취약하다.</strong> stochastic한 환경에서 높은 return은 좋은 행동 덕분일 수도 있고 운 덕분일 수도 있다. 아래
                        증명은 가장 높은 return을 조건으로 줬을 때 더 나쁜 행동을 고르는 예를 보인다(Paster et al., 2022와 Brandfonbrener et al.,
                        2022도 참고).</li>
                    <li><strong>목표 return을 사람이 정해야 한다.</strong> 어떤 return이 가능한지 알고 있어야 한다. 데이터에서 멀리 벗어난 수를
                        주면 어떻게 행동할지 알 수 없다.</li>
                    <li><strong>비용</strong>: attention은 층과 window마다 <InlineMath math="O(K^2 d)"/>, 행렬 곱은{" "}
                        <InlineMath math="O(K d^2)"/>이 든다.</li>
                </ul>}
            />

            <h2>{t("The Algorithm", "알고리즘")}</h2>
            <T
                en={<p>
                    Training is ordinary sequence modelling. The return enters again at test time, as a request. Compared with the
                    paper, the model here is tiny (width 32, two blocks, one attention head) and leaves out layer normalization
                    and dropout.
                </p>}
                ko={<p>
                    학습은 평범한 시퀀스 모델링이다. return은 실행할 때 다시 쓰이는데, 이때는 원하는 값을 적는다. 원 논문에 비하면 모델이 아주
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
                        the action token is the classic off-by-one error: the loss drops to zero and the policy is useless.</li>
                    <li>At test time the model sees its own past actions and the requested return.</li>
                    <li>Lower the request by the reward received. Forgetting this step asks for the full return again at every
                        state.</li>
                </ol>}
                ko={<ol>
                    <li>앞으로 받을 보상을 discount factor 없이 더한다. 그래야 보상을 빼면 정확히 다음 값이 된다.</li>
                    <li>window는 아무 데서나 시작한다. 그래서 걸음 중간에서 행동하는 법도 배운다. 시각 벡터는 window 안의 위치가 아니라 걸음의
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
                            behaviour policy 하나에서 얻은 데이터가 무한히 많고, 모델이 데이터에 정확히 맞으며, context가 한 스텝이라고
                            가정한다.
                        </p>
                        <p><strong>1단계.</strong> maximum likelihood는 데이터의 조건부 확률분포를 찾아낸다. Bayes 정리로 쓰면 다음과 같다.</p>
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
                        Decision Transformer does not produce it when asked for −13.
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
                        데이터에서 짧은 길을 찾아낸다. Decision Transformer는 −13을 요청해도 그 길로 가지 못한다.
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
