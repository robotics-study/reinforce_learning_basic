import {T, useTr} from "../../libs/i18n";
import {BlockMath, InlineMath} from "../../components/math/Tex";
import Terms from "../../components/math/Terms";
import Proof from "../../components/Proof";
import Pseudocode from "../../components/Pseudocode";
import Source from "../../components/Source";
import TrainingLab from "../../components/lab/TrainingLab";
import {PlayNetwork} from "../../components/lab/scenes_model_based";
import python from "../../../../python/rl/model_based/alphazero.py?raw";
import typescript from "../../libs/rl/algorithms/model_based/alphazero.ts?raw";

const NETWORK = "(\\mathbf{p}, v) = f_\\theta(s), \\qquad \\mathbf{p}_a \\approx \\pi(a \\mid s), \\qquad v \\approx \\mathbb{E}[z \\mid s]"
const PUCT = "a = \\arg\\max_a\\; Q(s,a) + c\\, P(s,a)\\, \\frac{\\sqrt{N(s)}}{1 + N(s,a)}"
const TARGET = "\\pi(a \\mid s) = \\frac{N(s,a)}{\\sum_b N(s,b)}, \\qquad L(\\theta) = (z - v)^2 - \\sum_a \\pi(a \\mid s) \\log \\mathbf{p}_a + \\kappa \\lVert \\theta \\rVert^2"
const MUZERO = "h_0 = \\mathrm{enc}_\\theta(o), \\qquad (r_{k+1}, h_{k+1}) = g_\\theta(h_k, a_k), \\qquad (\\mathbf{p}_k, v_k) = f_\\theta(h_k)"
const REGULARIZED = "\\bar\\pi = \\arg\\max_{y}\\; \\sum_a y_a Q_a - \\lambda \\sum_a P_a \\log \\frac{P_a}{y_a}, \\qquad \\lambda = \\frac{c}{\\sqrt N}"
const SOLUTION = "Q_a + \\lambda \\frac{P_a}{\\bar\\pi_a} = \\alpha \\quad\\Longrightarrow\\quad \\bar\\pi_a = \\frac{\\lambda P_a}{\\alpha - Q_a}"
const BALANCE = "Q_a + c\\,P_a \\frac{\\sqrt N}{1 + N_a} \\approx \\alpha \\quad\\Longrightarrow\\quad \\frac{N_a}{N} \\approx \\frac{c}{\\sqrt N}\\,\\frac{P_a}{\\alpha - Q_a}"
const IMPROVE = "\\sum_a \\bar\\pi_a Q_a \\;\\ge\\; \\sum_a P_a Q_a + \\lambda\\, \\mathrm{KL}(P \\,\\Vert\\, \\bar\\pi) \\;\\ge\\; \\sum_a P_a Q_a"

const PSEUDOCODE = `theta = random weights;  D = empty window of positions
for each iteration:
    for each self-play game:
        for each position s until the game ends:
            root = s with priors from the network, mixed with noise     # 1
            repeat M times:
                descend with PUCT to a leaf                             # 2
                expand the leaf: priors p and value v from the network  # 3
                back up v (or the real result if the game is over)      # 4
            pi = visit counts / total;  play a move drawn from pi       # 5
        store (s, pi, z) for every position, z = final result           # 6
    train theta on random minibatches of D                              # 7`

const AlphaZeroPage = () => {
    const t = useTr()
    return (
        <>
            <T
                en={<p>
                    Plain Monte Carlo tree search starts every search from zero. AlphaZero (Silver et al., 2018) adds a
                    neural network that outputs move probabilities and evaluates positions. The search uses the network, and the network is trained to
                    reproduce what the search found. Repeating this against itself, with no human games, the program reached
                    superhuman play in chess, shogi, and Go. Here the same loop learns tic-tac-toe in your browser, and since that game is
                    solved exactly, every step can be checked against perfect play.
                </p>}
                ko={<p>
                    보통의 Monte Carlo tree search는 매번 처음부터 search한다. AlphaZero(Silver et al., 2018)는 여기에 신경망을 더한다. 신경망은 둘 만한
                    수를 제안하고 자리를 평가한다. Search는 신경망을 쓰고, 신경망은 search가 찾아낸 답을 따라 하도록 학습한다. 사람의
                    기보 없이 자기 자신과 두면서 이 일을 되풀이해 체스, 쇼기, 바둑에서 사람을 넘어섰다. 여기서는 같은 알고리즘이 브라우저에서
                    tic-tac-toe를 배운다. 이 게임은 정답을 모두 계산할 수 있어서, 학습 과정을 완벽한 대국과 비교해 볼 수 있다.
                </p>}
            />

            <h2>{t("A Network for Policy and Value", "정책과 value를 함께 내는 신경망")}</h2>
            <T
                en={<>
                    <p>One network with two outputs reads the position, always from the side of the player to move:</p>
                    <BlockMath math={NETWORK}/>
                    <Terms items={[
                        ["s", "position. The input marks own stones and the opponent's stones in two separate planes"],
                        ["f_\\theta", "neural network with weights θ"],
                        ["\\mathbf{p}", <><strong>new term</strong>: prior, one probability per legal move</>],
                        ["v", "predicted result between −1 (loss) and 1 (win) for the player to move"],
                        ["z", "real result of the game for that player: 1, 0, or −1"],
                        ["\\pi", "policy found by the search"],
                    ]}/>
                    <p>
                        The value replaces the random rollout. When the search reaches a new position it asks the network once and backs up{" "}
                        <InlineMath math="v"/>. The prior narrows the search, because moves that look bad get few visits. At the start both
                        outputs are arbitrary. Real information enters only at the ends of games, where the rules give the true result.
                    </p>
                </>}
                ko={<>
                    <p>신경망 하나가 자리를 읽고 두 가지를 내놓는다. 자리는 언제나 둘 차례인 쪽에서 본다.</p>
                    <BlockMath math={NETWORK}/>
                    <Terms items={[
                        ["s", "자리. 내 돌과 상대 돌을 두 판에 나누어 표시해 입력한다"],
                        ["f_\\theta", "가중치가 θ인 신경망"],
                        ["\\mathbf{p}", <><strong>새로 추가된 항</strong>. prior. 둘 수 있는 수마다의 확률</>],
                        ["v", "둘 차례인 쪽에서 예측한 결과. −1(패)과 1(승) 사이의 값이다"],
                        ["z", "그쪽에서 본 실제 결과. 1, 0, −1 가운데 하나"],
                        ["\\pi", "search가 찾은 정책"],
                    ]}/>
                    <p>
                        Value는 무작위 rollout을 대신한다. Search가 새 자리에 닿으면 신경망을 한 번 계산해 <InlineMath math="v"/>를 거슬러
                        올려 보낸다. Prior는 search 범위를 좁힌다. 나빠 보이는 수에는 방문이 적게 간다. 처음에는 두 출력이 모두 근거 없는 값이다.
                        진짜 정보는 게임이 끝난 자리에서 규칙이 알려 주는 결과로만 들어온다.
                    </p>
                </>}
            />

            <h2>{t("PUCT Search", "PUCT search")}</h2>
            <T
                en={<>
                    <p>Selection uses a variant of UCB in which the prior scales the exploration bonus (after Rosin, 2011):</p>
                    <BlockMath math={PUCT}/>
                    <Terms items={[
                        ["Q(s,a)", "average value of the simulations that chose a in s, 0 before the first one"],
                        ["P(s,a)", <><strong>new term</strong>: prior of the move, from the network</>],
                        ["N(s), N(s,a)", "visits of the position and of the move"],
                        ["c", "exploration constant"],
                    ]}/>
                    <p>
                        Before any visit the order is given by the prior alone. As <InlineMath math="N(s,a)"/> grows the bonus fades and the
                        measured value decides. A move with a prior near zero would hardly ever be tried, even if the network is wrong
                        about it. For this reason self-play mixes random noise into the priors of the root. AlphaZero draws it from a
                        Dirichlet distribution whose parameter depends on the game. The demo uses Dirichlet(1, …, 1) with weight 0.25.
                    </p>
                </>}
                ko={<>
                    <p>선택에는 UCB를 변형해 prior로 exploration bonus의 크기를 조절하는 식을 쓴다(Rosin, 2011에서 나온 방식이다).</p>
                    <BlockMath math={PUCT}/>
                    <Terms items={[
                        ["Q(s,a)", "s에서 a를 고른 시뮬레이션의 평균 value. 한 번도 고르지 않았으면 0"],
                        ["P(s,a)", <><strong>새로 추가된 항</strong>. 신경망이 준 그 수의 prior</>],
                        ["N(s), N(s,a)", "그 자리와 그 수의 방문 횟수"],
                        ["c", "exploration 상수"],
                    ]}/>
                    <p>
                        아직 방문이 없을 때는 prior만으로 순서가 정해진다. <InlineMath math="N(s,a)"/>가 커지면 bonus가 줄고 측정한 value가
                        결정한다. Prior가 0에 가까운 수는 신경망이 잘못 본 것이라도 거의 시도되지 않는다. 그래서 self-play에서는 root의 prior에
                        무작위 noise를 섞는다. AlphaZero는 게임에 맞춘 Dirichlet 분포를 쓴다. 데모는 Dirichlet(1, …, 1)을 0.25의 비율로 섞는다.
                    </p>
                </>}
            />

            <h2>{t("Self-Play and Policy Improvement", "Self-play와 policy improvement")}</h2>
            <T
                en={<>
                    <p>
                        After the simulations the visit counts form a policy that is usually better than the prior the search started with.
                        The network is trained toward that policy and toward the result of the game:
                    </p>
                    <BlockMath math={TARGET}/>
                    <Terms items={[
                        ["\\pi(a \\mid s)", <><strong>new term</strong>: share of the root visits that went to move a, the target of the policy output</>],
                        ["N(s,a)", "visit count of the move at the root; b runs over all legal moves"],
                        ["L(\\theta)", "loss for one position"],
                        ["z, v", "real and predicted result for the player to move"],
                        ["\\mathbf{p}_a", "probability that the network gives to move a"],
                        ["\\kappa", "weight decay coefficient"],
                    ]}/>
                    <p>
                        This is policy iteration. The search is the improvement step, the training of <InlineMath math="v"/> is the evaluation
                        step, and copying <InlineMath math="\pi"/> into the network gives the next search a better prior. The proof
                        below shows in which sense the search improves the prior. The demo measures it: on the positions of self-play it
                        compares how often the network alone and the search pick a move that perfect play would also pick.
                    </p>
                </>}
                ko={<>
                    <p>
                        시뮬레이션이 끝나면 방문 횟수가 정책 하나를 이룬다. 대개 search를 시작할 때의 prior보다 낫다. 신경망은 이 정책과 게임의
                        결과를 목표로 학습한다.
                    </p>
                    <BlockMath math={TARGET}/>
                    <Terms items={[
                        ["\\pi(a \\mid s)", <><strong>새로 추가된 항</strong>. root의 방문 가운데 수 a로 간 비율. 정책 출력의 target이다</>],
                        ["N(s,a)", "root에서 그 수를 방문한 횟수. b는 둘 수 있는 모든 수를 돈다"],
                        ["L(\\theta)", "자리 하나에 대한 손실"],
                        ["z, v", "둘 차례인 쪽에서 본 실제 결과와 예측"],
                        ["\\mathbf{p}_a", "신경망이 수 a에 준 확률"],
                        ["\\kappa", "weight decay 계수"],
                    ]}/>
                    <p>
                        이것은 policy iteration이다. Search가 policy improvement, <InlineMath math="v"/>의 학습이 policy evaluation에 해당한다.{" "}
                        <InlineMath math="\pi"/>를 신경망에 학습시키면 다음 search는 더 좋은 prior에서 시작한다. Search가 어떤 뜻에서 prior를
                        개선하는지는 아래 증명에 있다. 데모에서는 직접 잰다. Self-play에 나온 자리에서 신경망만 쓸 때와 search를 할 때, 완벽한
                        대국과 같은 수를 고르는 비율을 비교한다.
                    </p>
                </>}
            />

            <h2>{t("MuZero: Search in a Learned Model", "MuZero: 학습한 모델에서의 search")}</h2>
            <T
                en={<>
                    <p>
                        AlphaZero needs the rules to simulate moves. MuZero (Schrittwieser et al., 2020) learns a model for the search
                        instead. It has three parts:
                    </p>
                    <BlockMath math={MUZERO}/>
                    <Terms items={[
                        ["o", "observation, for example a board or a stack of video frames"],
                        ["\\mathrm{enc}_\\theta", <><strong>new term</strong>: representation network, produces the first hidden state</>],
                        ["h_k", <><strong>new term</strong>: hidden state after k imagined actions</>],
                        ["g_\\theta", <><strong>new term</strong>: dynamics network, predicts the reward and the next hidden state</>],
                        ["a_k", "action tried by the search"],
                        ["r_{k+1}", "predicted reward"],
                        ["f_\\theta, \\mathbf{p}_k, v_k", "prediction network with its policy and value, as in AlphaZero"],
                    ]}/>
                    <p>
                        The tree search runs on hidden states. Training unrolls the model for a few steps along the actions of a stored game and
                        asks the predicted policy, value, and reward to match the search policy, the observed return, and the observed reward.
                        Nothing forces the hidden state to encode the whole observation. It only has to carry what planning needs. Legal moves
                        are known only at the root, and inside the tree the model may continue past the end of a game. With rewards, a discount
                        and a rescaling of the values, the same method also plays Atari games.
                    </p>
                    <p>The demo below is AlphaZero with the true rules. MuZero is described here but not implemented on this site.</p>
                </>}
                ko={<>
                    <p>
                        AlphaZero가 수를 시뮬레이션하려면 규칙을 알아야 한다. MuZero(Schrittwieser et al., 2020)는 search에 쓸 모델을 학습한다.
                        모델은 세 부분으로 되어 있다.
                    </p>
                    <BlockMath math={MUZERO}/>
                    <Terms items={[
                        ["o", "관측. 게임판이나 연속한 화면 몇 장"],
                        ["\\mathrm{enc}_\\theta", <><strong>새로 추가된 항</strong>. representation network. 첫 hidden state를 만든다</>],
                        ["h_k", <><strong>새로 추가된 항</strong>. 상상한 행동 k개 뒤의 hidden state</>],
                        ["g_\\theta", <><strong>새로 추가된 항</strong>. dynamics network. 보상과 다음 hidden state를 예측한다</>],
                        ["a_k", "search가 시도하는 행동"],
                        ["r_{k+1}", "예측한 보상"],
                        ["f_\\theta, \\mathbf{p}_k, v_k", "AlphaZero처럼 정책과 value를 내는 prediction network"],
                    ]}/>
                    <p>
                        Tree search는 hidden state 위에서 돈다. 학습할 때는 저장된 게임의 행동을 따라 모델을 몇 스텝 펼치고, 예측한 정책, value, 보상이
                        search 정책, 관측한 return, 관측한 보상과 같아지게 한다. Hidden state가 관측 전체를 담아야 한다는 조건은 없다. Planning에 필요한
                        것만 담으면 된다. 둘 수 있는 수는 root에서만 알고, 트리 안에서는 게임이 끝난 뒤까지 계속 상상할 수도 있다. 보상과 discount factor,
                        value의 크기 조정을 더하면 같은 방법으로 Atari 게임도 한다.
                    </p>
                    <p>아래 데모는 진짜 규칙을 쓰는 AlphaZero다. MuZero는 설명만 하고 이 사이트에서 구현하지 않았다.</p>
                </>}
            />

            <h2>{t("Properties and Complexity", "성질과 복잡도")}</h2>
            <T
                en={<ul>
                    <li><strong>No general convergence proof.</strong> With exact values and tabular policies the loop resembles policy
                        iteration. With a neural network, finite search, and data from its own play there is no guarantee, and self-play can
                        leave positions unexplored that another opponent would reach.</li>
                    <li><strong>The search corrects the network</strong>, also at play time. More simulations per move make the same network
                        stronger.</li>
                    <li><strong>Cost per move</strong>: one network evaluation per simulation. Almost all time goes into self-play, which is easy
                        to run in parallel.</li>
                    <li><strong>Scope</strong>: two-player zero-sum games with perfect information and discrete moves, in the form shown here.
                        Hidden information, as in poker, needs different methods.</li>
                </ul>}
                ko={<ul>
                    <li><strong>일반적인 수렴 증명은 없다.</strong> Value가 정확하고 정책이 표라면 이 과정은 policy iteration과 비슷하다. 신경망과
                        유한한 search, self-play의 데이터를 쓰면 보장이 없다. 다른 상대라면 만들었을 자리를 self-play가 한 번도 지나지 않을 수
                        있다.</li>
                    <li><strong>Search가 신경망의 실수를 고친다.</strong> 실제로 둘 때도 마찬가지다. 같은 신경망이라도 시뮬레이션을 늘리면 더
                        강해진다.</li>
                    <li><strong>한 수의 비용</strong>은 시뮬레이션마다 신경망 계산 한 번이다. 시간은 거의 self-play에 들고, 이 부분은 병렬로
                        돌리기 쉽다.</li>
                    <li><strong>적용 범위</strong>는 여기 나온 형태로는 두 사람이 하는 제로섬, 완전 정보, 이산 행동 게임이다. 포커처럼 숨은
                        정보가 있으면 다른 방법이 필요하다.</li>
                </ul>}
            />

            <h2>{t("The Algorithm", "알고리즘")}</h2>
            <T
                en={<p>
                    Self-play and training alternate. The demo plays 10 games with 32 simulations per move, then trains on 60 minibatches.
                </p>}
                ko={<p>
                    Self-play와 학습을 번갈아 한다. 데모는 한 수에 시뮬레이션 32번으로 10판을 두고 minibatch 60개로 학습한다.
                </p>}
            />
            <Pseudocode code={PSEUDOCODE}/>
            <T
                en={<ol>
                    <li>Mix noise into the root priors only, and only in self-play. Deeper nodes and evaluation games use the priors as they
                        are.</li>
                    <li>Select with PUCT. The value of a child is stored for the player who chooses it.</li>
                    <li>Expand with one network call. Give illegal moves probability 0 and renormalize.</li>
                    <li>Back up with alternating sign, since a good position for one player is bad for the other. A wrong sign here still
                        runs without an error and learns nothing useful.</li>
                    <li>Draw the move from the visit counts, so that games differ. In a match the most visited move is played instead.</li>
                    <li>Store the final result for every position, seen by the player who was to move there.</li>
                    <li>Train on a window of recent positions. Older games came from weaker networks and are dropped.</li>
                </ol>}
                ko={<ol>
                    <li>Noise는 root의 prior에만, self-play에서만 섞는다. 더 깊은 노드와 평가용 대국에서는 prior를 그대로 쓴다.</li>
                    <li>PUCT로 고른다. 자식의 value는 그 자식을 고르는 쪽에서 본 값으로 저장한다.</li>
                    <li>신경망을 한 번 계산해 노드를 확장한다. 둘 수 없는 수의 확률은 0으로 하고 다시 정규화한다.</li>
                    <li>부호를 번갈아 바꾸며 거슬러 올라간다. 한쪽에 좋은 자리는 상대에게 나쁘다. 부호가 틀려도 오류 없이 돌아가지만 쓸모 있는
                        것을 배우지 못한다.</li>
                    <li>방문 횟수에 비례해 수를 뽑는다. 그래야 대국이 서로 달라진다. 시합에서는 가장 많이 방문한 수를 둔다.</li>
                    <li>모든 자리에 최종 결과를 저장한다. 그 자리에서 둘 차례였던 쪽에서 본 결과다.</li>
                    <li>최근 자리들만 모아 학습한다. 오래된 대국은 약한 신경망이 둔 것이라 버린다.</li>
                </ol>}
            />

            <Proof title={t("Search as regularized policy improvement", "Regularized policy improvement로 본 search")}>
                <T
                    en={<>
                        <p>
                            Grill et al. (2020) relate the visit counts to an optimization problem. <strong>Assume</strong> that the values{" "}
                            <InlineMath math="Q_a"/> at a node are fixed and all priors are positive. Define the policy that maximizes the value
                            with a penalty for leaving the prior:
                        </p>
                        <BlockMath math={REGULARIZED}/>
                        <Terms items={[
                            ["\\bar\\pi", "solution, the regularized policy"],
                            ["y", "any probability distribution over the moves"],
                            ["Q_a, P_a", "value and prior of move a"],
                            ["\\lambda", "strength of the penalty, which decreases as the visits N grow"],
                            ["c, N", "PUCT constant and number of visits of the node"],
                        ]}/>
                        <p><strong>Step 1.</strong> The objective is concave. Setting its derivative equal to a Lagrange multiplier gives</p>
                        <BlockMath math={SOLUTION}/>
                        <Terms items={[
                            ["\\alpha", "multiplier of the constraint that the probabilities sum to 1"],
                            ["\\bar\\pi_a", "probability of move a in the solution"],
                            ["Q_a, P_a, \\lambda", "value, prior, and penalty strength"],
                        ]}/>
                        <p>
                            <strong>Step 2.</strong> PUCT always visits the move with the largest score, and each visit lowers that score. After
                            many visits the scores of the visited moves are therefore nearly equal to a common level:
                        </p>
                        <BlockMath math={BALANCE}/>
                        <Terms items={[
                            ["N_a", "visits of move a"],
                            ["\\alpha", "common level of the PUCT scores"],
                            ["Q_a, P_a, c, N", "value, prior, PUCT constant, and visits of the node"],
                        ]}/>
                        <p>
                            This has the same form as step 1, so the visit shares approximate <InlineMath math="\bar\pi"/>. The approximation is
                            a heuristic for finite <InlineMath math="N"/>, because counts are integers and <InlineMath math="Q_a"/> changes
                            during the search.
                        </p>
                        <p><strong>Step 3.</strong> <InlineMath math="\bar\pi"/> maximizes the objective, so it scores at least as well as{" "}
                            <InlineMath math="y = P"/>, whose penalty is 0:</p>
                        <BlockMath math={IMPROVE}/>
                        <Terms items={[
                            ["\\mathrm{KL}(P \\Vert \\bar\\pi)", "the penalty term, never negative"],
                            ["\\bar\\pi_a, P_a, Q_a", "regularized policy, prior, and value of move a"],
                            ["\\lambda", "penalty strength"],
                        ]}/>
                        <p>
                            Hence <InlineMath math="\bar\pi"/> is at least as good as the prior <em>as measured by</em>{" "}
                            <InlineMath math="Q"/>. If the values are wrong, the improvement may not be real. <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                    ko={<>
                        <p>
                            Grill et al.(2020)은 방문 횟수를 최적화 문제의 해로 해석했다. 한 노드에서 value <InlineMath math="Q_a"/>가 고정되어
                            있고 prior가 모두 양수라고 <strong>가정</strong>한다. prior에서 벗어나는 데 penalty를 주면서 value를 최대화하는 정책을
                            생각하자.
                        </p>
                        <BlockMath math={REGULARIZED}/>
                        <Terms items={[
                            ["\\bar\\pi", "이 문제의 해. regularized policy"],
                            ["y", "수에 대한 임의의 확률분포"],
                            ["Q_a, P_a", "수 a의 value와 prior"],
                            ["\\lambda", "penalty의 세기. 방문 횟수 N이 늘면 작아진다"],
                            ["c, N", "PUCT 상수와 노드의 방문 횟수"],
                        ]}/>
                        <p><strong>1단계.</strong> Objective는 concave다. 미분한 값을 Lagrange multiplier와 같게 놓으면 다음을 얻는다.</p>
                        <BlockMath math={SOLUTION}/>
                        <Terms items={[
                            ["\\alpha", "확률의 합이 1이라는 제약의 승수"],
                            ["\\bar\\pi_a", "해에서 수 a의 확률"],
                            ["Q_a, P_a, \\lambda", "value, prior, penalty의 세기"],
                        ]}/>
                        <p>
                            <strong>2단계.</strong> PUCT는 언제나 점수가 가장 큰 수를 방문하고, 방문하면 그 점수가 내려간다. 그래서 방문이 많이
                            쌓이면 방문한 수들의 점수가 거의 같은 수준이 된다.
                        </p>
                        <BlockMath math={BALANCE}/>
                        <Terms items={[
                            ["N_a", "수 a의 방문 횟수"],
                            ["\\alpha", "PUCT 점수의 공통 수준"],
                            ["Q_a, P_a, c, N", "value, prior, PUCT 상수, 노드의 방문 횟수"],
                        ]}/>
                        <p>
                            1단계와 같은 꼴이므로 방문 비율은 <InlineMath math="\bar\pi"/>를 근사한다. <InlineMath math="N"/>이 유한할 때 이 근사는
                            엄밀하지 않다. 횟수는 정수이고 <InlineMath math="Q_a"/>도 search하는 동안 변하기 때문이다.
                        </p>
                        <p><strong>3단계.</strong> <InlineMath math="\bar\pi"/>는 objective를 최대화한다. 따라서 penalty가 0인{" "}
                            <InlineMath math="y = P"/>보다 나쁘지 않다.</p>
                        <BlockMath math={IMPROVE}/>
                        <Terms items={[
                            ["\\mathrm{KL}(P \\Vert \\bar\\pi)", "penalty 항. 음수가 되지 않는다"],
                            ["\\bar\\pi_a, P_a, Q_a", "regularized policy, prior, 수 a의 value"],
                            ["\\lambda", "penalty의 세기"],
                        ]}/>
                        <p>
                            그러므로 <InlineMath math="\bar\pi"/>는 <InlineMath math="Q"/>로 <em>쟀을 때</em> prior보다 나쁘지 않다. Value가 틀렸다면
                            실제로는 나아지지 않을 수도 있다. <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                />
            </Proof>

            <h2>Demo</h2>
            <T
                en={<>
                    <p>
                        Press Train and play against the network while it learns. The percentages are its probabilities for the moves of the
                        side to move. The left chart shows matches of the network alone, without search, where a win counts 1 and a draw ½.
                        Perfect play never loses, so 0.5 is the best possible score against it. The right chart shows how often the choice is
                        one that perfect play could make: for the network on all 4,520 unfinished positions, and on the self-play positions for the
                        network and for the search. The untrained network is already right on about 60% of all positions, since many of
                        them have several correct moves.
                    </p>
                    <ul>
                        <li>With the default settings the network scored between 0.45 and 0.5 against perfect play at the end of our runs, after
                            1,500 games, and was right on 93 to 95% of all positions.</li>
                        <li><code>simulations = 4</code> gives a search too weak to improve on the prior. Progress is slow and on some seeds
                            absent.</li>
                        <li><code>search_targets = off</code> trains on the move that was played and discards the visit counts. It learns
                            more slowly, with about 80% correct positions after 1,000 games.</li>
                        <li><code>noise = 0</code> still does reasonably well in matches, but its share of correct moves over all positions stops near 80%, because
                            self-play keeps repeating similar games.</li>
                    </ul>
                    <p>
                        Differences to the paper: a small fully connected network instead of a deep residual one, Adam, no parallel search, and
                        moves are sampled from the visit counts during the whole game.
                    </p>
                </>}
                ko={<>
                    <p>
                        학습을 누르고, 배우는 중인 신경망과 직접 두어 볼 수 있다. 칸의 퍼센트는 지금 둘 차례인 쪽의 수에 신경망이 준 확률이다. 왼쪽
                        그래프는 search 없이 신경망만으로 둔 시합의 점수다. 이기면 1, 비기면 ½이다. 완벽한 상대는 지지 않으므로 그 상대로는 0.5가
                        최고점이다. 오른쪽 그래프는 완벽한 대국에서도 둘 수 있는 수를 고른 비율이다. 아직 끝나지 않은 자리 4,520개 전체에서 신경망이
                        맞힌 비율과, self-play에 나온 자리에서 신경망과 search가 맞힌 비율을 보여 준다. 학습 전에도 전체 자리의 약 60%를
                        맞힌다. 정답이 여러 개인 자리가 많기 때문이다.
                    </p>
                    <ul>
                        <li>기본 설정으로 끝까지 돌리면(1,500판) 완벽한 상대에게 0.45에서 0.5 사이의 점수가 나왔고, 전체 자리의 93~95%를 맞혔다.</li>
                        <li><code>simulations = 4</code>면 search가 너무 약해 prior를 별로 개선하지 못한다. 학습이 느리고 seed에 따라서는 거의
                            늘지 않는다.</li>
                        <li><code>search_targets = off</code>는 방문 횟수를 버리고 실제로 둔 수만 따라 한다. 더 느리게 배워서 1,000판 뒤에 약 80%를
                            맞힌다.</li>
                        <li><code>noise = 0</code>이면 시합은 그런대로 하지만 전체 자리의 정답률이 80% 근처에서 멈춘다. Self-play가 비슷한 대국만
                            되풀이하기 때문이다.</li>
                    </ul>
                    <p>
                        논문과 다른 점은 다음과 같다. 깊은 residual network 대신 작은 fully connected network를 쓰고, 최적화는 Adam으로 하며, search를 병렬로
                        돌리지 않는다. 수는 대국이 끝날 때까지 방문 횟수에 비례해 뽑는다.
                    </p>
                </>}
            />
            <TrainingLab
                slug="alphazero"
                label={t("AlphaZero on tic-tac-toe", "tic-tac-toe를 배우는 AlphaZero")}
                xLabel={{en: "self-play games", ko: "self-play 대국 수"}}
                controls={[
                    {name: "simulations", values: [4, 32, 100]},
                    {name: "noise", values: [0, 0.25]},
                    {name: "search_targets", values: [true, false]},
                    {name: "c_puct", values: [0.3, 1.5, 6]},
                ]}
                charts={[
                    {
                        title: {en: "Match score, network only", ko: "신경망만으로 둔 시합 점수"}, smooth: 10, yRange: [0, 1],
                        series: [
                            {metric: "vs_random", label: {en: "vs random", ko: "무작위 상대"}},
                            {metric: "vs_perfect", label: {en: "vs perfect", ko: "완벽한 상대"}},
                        ],
                        marks: [{y: 0.5, label: {en: "best possible vs perfect", ko: "완벽한 상대로 낼 수 있는 최고점"}}],
                    },
                    {
                        title: {en: "Share of positions with an optimal move", ko: "optimal move를 고른 비율"}, smooth: 5, yRange: [0.4, 1],
                        series: [
                            {metric: "optimal", label: {en: "network, all positions", ko: "신경망, 전체 자리"}},
                            {metric: "prior_optimal", label: {en: "network, self-play", ko: "신경망, self-play"}},
                            {metric: "search_optimal", label: {en: "search, self-play", ko: "search, self-play"}},
                        ],
                    },
                ]}
                scene={({frame, params}) => (
                    <PlayNetwork weights={frame.arrays.weights} hidden={Number(params.hidden)} cPuct={Number(params.c_puct)}/>
                )}
            />

            <h2>Implementation</h2>
            <Source section="model_based" slug="alphazero" python={python} typescript={typescript}/>

            <h2>References</h2>
            <ul>
                <li>
                    D. Silver et al.,{" "}
                    <a href="https://doi.org/10.1126/science.aar6404" target="_blank" rel="noopener noreferrer">
                        <em>A general reinforcement learning algorithm that masters chess, shogi, and Go through self-play</em></a>,
                    Science 362, 2018.
                </li>
                <li>
                    D. Silver et al.,{" "}
                    <a href="https://doi.org/10.1038/nature24270" target="_blank" rel="noopener noreferrer">
                        <em>Mastering the game of Go without human knowledge</em></a>, Nature 550, 2017.
                </li>
                <li>
                    J. Schrittwieser et al.,{" "}
                    <a href="https://doi.org/10.1038/s41586-020-03051-4" target="_blank" rel="noopener noreferrer">
                        <em>Mastering Atari, Go, Chess and Shogi by Planning with a Learned Model</em></a>, Nature 588, 2020.
                </li>
                <li>
                    J.-B. Grill et al.,{" "}
                    <a href="https://arxiv.org/abs/2007.12509" target="_blank" rel="noopener noreferrer">
                        <em>Monte-Carlo Tree Search as Regularized Policy Optimization</em></a>, ICML 2020.
                </li>
                <li>
                    C. D. Rosin,{" "}
                    <a href="https://doi.org/10.1007/s10472-011-9258-6" target="_blank" rel="noopener noreferrer">
                        <em>Multi-armed bandits with episode context</em></a>, Annals of Mathematics and Artificial Intelligence 61, 2011.
                </li>
            </ul>
        </>
    )
}

export default AlphaZeroPage
