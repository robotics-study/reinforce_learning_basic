import {T, useTr} from "../../libs/i18n";
import {BlockMath, InlineMath} from "../../components/math/Tex";
import Terms from "../../components/math/Terms";
import Proof from "../../components/Proof";
import Pseudocode from "../../components/Pseudocode";
import Source from "../../components/Source";
import TrainingLab from "../../components/lab/TrainingLab";
import {Board, PlayMcts, SearchScene} from "../../components/lab/scenes_model_based";
import {POSITIONS} from "../../libs/rl/algorithms/model_based/mcts";
import {GAMES} from "../../libs/rl/envs/boardgame";
import python from "../../../../python/rl/model_based/mcts.py?raw";
import typescript from "../../libs/rl/algorithms/model_based/mcts.ts?raw";

const UCT = "a = \\arg\\max_{a}\\; \\frac{W(s,a)}{N(s,a)} + c\\sqrt{\\frac{\\ln N(s)}{N(s,a)}}"
const BACKUP = "N(s,a) \\leftarrow N(s,a) + 1, \\qquad W(s,a) \\leftarrow W(s,a) + z_{p(s)}"
const AVERAGE = "\\bar X_n = \\sum_{a} \\frac{n_a}{n}\\, \\hat q_a(n_a)"
const LIMIT = "\\big|\\bar X_n - q_{a^*}\\big| \\;\\le\\; \\big|\\hat q_{a^*}(n_{a^*}) - q_{a^*}\\big| + \\sum_{a \\ne a^*} \\frac{n_a}{n}"

const PSEUDOCODE = `root = node of the current position
repeat for the available time:
    s = root
    while every move of s has been tried and s is not terminal:   # 1 selection
        s = child of s with the largest UCT score
    if s is not terminal:                                         # 2 expansion
        add one untried child of s and move to it
    play uniformly random moves until the game ends, result z     # 3 rollout
    for every node on the path:                                   # 4 backup
        N += 1
        W += z seen by the player who moved into the node
play the move whose child has the most visits                     # 5`

// edges 자리에서 O의 수마다 random rollout의 결과를 정확히 평균한 값 (이기면 1, 비기면 1/2).
const RANDOM_SCORES: Record<number, string> = {0: "0.48", 2: "0.37", 4: "0.37", 6: "0.50", 7: "0.28", 8: "0.33"}

const MctsPage = () => {
    const t = useTr()
    const [, trap] = POSITIONS.edges
    return (
        <>
            <T
                en={<p>
                    Board games come with a perfect model, the rules, but the tree of all continuations is far too large to search.
                    Monte Carlo tree search (Coulom, 2006; Kocsis &amp; Szepesvári, 2006) grows only a small part of that tree. It
                    plays many quick games from the current position, keeps statistics at the positions they pass through, and uses
                    those statistics to decide where to look next. It needs no evaluation function and can be stopped at any moment.
                    AlphaZero uses the same tree search with a neural network in place of the random rollouts.
                </p>}
                ko={<p>
                    보드게임에는 규칙이라는 완벽한 모델이 있다. 하지만 이어질 수 있는 모든 수의 트리는 너무 커서 다 뒤질 수 없다. Monte Carlo
                    tree search(Coulom, 2006; Kocsis &amp; Szepesvári, 2006)는 그 트리의 작은 일부만 키운다. 현재 자리에서 빠른 대국을 많이
                    두고, 지나간 자리마다 통계를 남기고, 그 통계로 다음에 볼 곳을 정한다. 평가 함수가 필요 없고 언제 멈춰도 답을 낼 수 있다.
                    AlphaZero도 이 tree search를 쓴다. 다만 random rollout 자리에 신경망을 넣는다.
                </p>}
            />

            <h2>{t("Evaluating Moves with Random Rollouts", "Random rollout으로 수 평가하기")}</h2>
            <T
                en={<>
                    <p>
                        The simplest way to judge a move without knowledge of the game is to play it and then finish the game with random
                        moves many times. The average result, with 1 for a win, ½ for a draw, and 0 for a loss, is the score of the move.
                        This is flat Monte Carlo. It is cheap and often sensible, but it measures how good the move is when both sides
                        play at random from then on. We want to know how good it is against a strong opponent.
                    </p>
                    <p>
                        In this position O is to move. The numbers are the exact averages over random rollouts.
                    </p>
                </>}
                ko={<>
                    <p>
                        게임에 대한 지식 없이 수를 평가하는 가장 간단한 방법은, 그 수를 둔 다음 끝까지 무작위로 두는 일을 여러 번 하는 것이다.
                        이기면 1, 비기면 ½, 지면 0으로 세어 평균한 값이 그 수의 점수다. 이것을 flat Monte Carlo라고 한다. 계산이 싸고 대체로
                        그럴듯한 답을 준다. 그러나 이 점수는 양쪽이 그 뒤로 무작위로 둘 때 그 수가 얼마나 좋은지를 잰다. 우리가 알고 싶은 것은
                        상대가 잘 둘 때의 결과다.
                    </p>
                    <p>
                        아래는 O가 둘 차례다. 숫자는 random rollout의 결과를 정확히 평균한 값이다.
                    </p>
                </>}
            />
            <figure className="my-4">
                <Board game={GAMES.tictactoe} cells={trap} notes={trap.map((_, a) => RANDOM_SCORES[a] ?? null)} outline={[2, 8]}
                       maxWidth={200}/>
                <figcaption className="text-xs text-muted text-center mt-2">
                    {t("Score of each move for O under random play. Only the two framed moves avoid a loss.",
                        "random rollout으로 매긴 O의 점수. 테두리가 있는 두 수만 지지 않는다.")}
                </figcaption>
            </figure>
            <T
                en={<p>
                    Random play prefers the lower left corner. That move loses, because X answers in the upper right corner and threatens
                    the top row and the right column at once. Random opponents rarely find that reply, so the average does not show it. More random rollouts only measure the wrong quantity more accurately. The opponent inside the simulation has to become better as the
                    search goes on, and the tree provides this.
                </p>}
                ko={<p>
                    Random rollout은 왼쪽 아래 구석을 가장 좋게 본다. 그런데 거기 두면 진다. X가 오른쪽 위 구석에 두면 윗줄과 오른쪽 줄을 동시에
                    위협하기 때문이다. 무작위로 두는 상대는 이 수를 잘 찾지 못하므로 평균에는 잘 드러나지 않는다. 대국 수를 늘려도 엉뚱한 값을 더
                    정확하게 잴 뿐이다. Search가 진행될수록 시뮬레이션 속의 상대도 잘 두어야 하는데, 트리가 그 일을 한다.
                </p>}
            />

            <h2>{t("UCT and the Four Phases", "UCT와 네 단계")}</h2>
            <T
                en={<>
                    <p>
                        Each simulation has four phases. <strong>Selection</strong> walks down the existing tree.{" "}
                        <strong>Expansion</strong> adds one new node. The <strong>rollout</strong> finishes the game at random.{" "}
                        <strong>Backup</strong> writes the result into every node on the path. In the selection phase each node is treated
                        as a multi-armed bandit whose arms are the moves, and UCB1 (Auer et al., 2002) chooses among them:
                    </p>
                    <BlockMath math={UCT}/>
                    <Terms items={[
                        ["s, a", "position and move"],
                        ["N(s,a)", "how often move a was chosen in s"],
                        ["W(s,a)", "sum of the results of those simulations, seen by the player to move in s"],
                        ["N(s)", "visits of s"],
                        ["c", <><strong>new term</strong>: exploration constant. UCB1 with results in [0, 1] uses <InlineMath math="\sqrt2"/></>],
                        ["\\ln", "natural logarithm"],
                    ]}/>
                    <p>
                        The first term prefers moves that did well. The second is large for moves that were tried rarely, and it grows slowly
                        while a move is ignored, so no move is dropped for good. The backup is
                    </p>
                    <BlockMath math={BACKUP}/>
                    <Terms items={[
                        ["N(s,a), W(s,a)", "visit count and sum of results, updated for every move on the path"],
                        ["p(s)", "the player to move in s"],
                        ["z_{p(s)}", "result of the simulation for that player: 1 win, ½ draw, 0 loss"],
                    ]}/>
                    <p>
                        Each player maximizes their own result. A win for X therefore raises the averages of the moves X made and lowers
                        those of O. As the visits of a node concentrate on the best reply, its average approaches the value of that reply.
                        In this way the search approximates minimax gradually, although it only ever computes averages.
                    </p>
                </>}
                ko={<>
                    <p>
                        시뮬레이션 한 번은 네 단계로 이루어진다. <strong>Selection</strong>은 이미 있는 트리를 따라 내려간다.{" "}
                        <strong>Expansion</strong>은 새 노드 하나를 붙인다. <strong>Rollout</strong>은 무작위로 두어 게임을 끝낸다.{" "}
                        <strong>Backup</strong>은 결과를 지나온 모든 노드에 적는다. Selection 단계에서는 각 노드를 수를 arm으로 하는 multi-armed bandit으로
                        보고 UCB1(Auer et al., 2002)로 고른다.
                    </p>
                    <BlockMath math={UCT}/>
                    <Terms items={[
                        ["s, a", "자리와 수"],
                        ["N(s,a)", "s에서 수 a를 고른 횟수"],
                        ["W(s,a)", "그 시뮬레이션들의 결과를 s에서 둘 차례인 쪽에서 보고 더한 값"],
                        ["N(s)", "s를 방문한 횟수"],
                        ["c", <><strong>새로 추가된 항</strong>. exploration 상수. 결과가 [0, 1]일 때 UCB1은 <InlineMath math="\sqrt2"/>를 쓴다</>],
                        ["\\ln", "자연로그"],
                    ]}/>
                    <p>
                        첫 항은 성적이 좋았던 수를 고르게 한다. 둘째 항은 적게 둔 수에서 크고, 고르지 않는 동안 천천히 커진다. 그래서 어떤 수도
                        영영 버려지지 않는다. Backup은 다음과 같다.
                    </p>
                    <BlockMath math={BACKUP}/>
                    <Terms items={[
                        ["N(s,a), W(s,a)", "방문 횟수와 결과의 합. 지나온 모든 수에서 고친다"],
                        ["p(s)", "s에서 둘 차례인 쪽"],
                        ["z_{p(s)}", "그쪽에서 본 시뮬레이션 결과. 이기면 1, 비기면 ½, 지면 0"],
                    ]}/>
                    <p>
                        두 사람은 각자 자기 결과를 최대화한다. X가 이기면 X가 둔 수들의 평균은 올라가고 O가 둔 수들의 평균은 내려간다. 어떤
                        노드의 방문이 가장 좋은 응수에 몰리면, 그 노드의 평균은 그 응수의 값에 가까워진다. Search는 평균만 계산하지만 이렇게 해서
                        minimax에 점점 다가간다.
                    </p>
                </>}
            />

            <h2>{t("Properties and Complexity", "성질과 복잡도")}</h2>
            <T
                en={<ul>
                    <li><strong>Consistency.</strong> Kocsis &amp; Szepesvári (2006) state that for finite-horizon problems with bounded
                        rewards the probability of choosing a wrong move at the root goes to 0 as the number of simulations grows. Shah et
                        al. (2020) point out that the published proof is incomplete. It needs the regret inside the tree to concentrate
                        exponentially, which has not been established for the logarithmic bonus. They prove convergence of the root value
                        for deterministic transitions and a fixed depth when the bonus is polynomial, for example of the order{" "}
                        <InlineMath math="N(s)^{1/4} / \sqrt{N(s,a)}"/>. The error is then <InlineMath math="O(n^{-1/2})"/> in the number of
                        simulations <InlineMath math="n"/>, plus a term for the error of the leaf evaluation.</li>
                    <li><strong>The worst case is very slow.</strong> Coquelin &amp; Munos (2007) show that the regret of UCT can be doubly
                        exponential in the depth of the tree.</li>
                    <li><strong>Anytime.</strong> The statistics give a usable answer after any number of simulations.</li>
                    <li><strong>Cost.</strong> One simulation takes <InlineMath math="O(d \cdot b)"/> for selecting among{" "}
                        <InlineMath math="b"/> moves on <InlineMath math="d"/> levels, plus the rollout. Memory grows by at most one node per
                        simulation.</li>
                    <li><strong>Needs a model</strong> that can be restarted from any position. For games with chance events, chance nodes
                        have to be added.</li>
                </ul>}
                ko={<ul>
                    <li><strong>Consistency.</strong> Kocsis &amp; Szepesvári(2006)는 horizon이 유한하고 보상이 유계이면, 시뮬레이션을 늘릴 때 root에서
                        틀린 수를 고를 확률이 0으로 간다고 했다. Shah et al.(2020)은 그 증명이 완전하지 않다고 지적한다. 트리 안의 regret이
                        지수적으로 집중되어야 하는데, 로그 bonus에 대해서는 이것이 확인되지 않았다. 이들은 transition이 deterministic하고 깊이가 고정된
                        경우에 <InlineMath math="N(s)^{1/4} / \sqrt{N(s,a)}"/> 같은 다항식 bonus를 쓰면 root의 value가 수렴함을 증명했다.
                        시뮬레이션이 <InlineMath math="n"/>번일 때 오차는 <InlineMath math="O(n^{-1/2})"/>에 잎을 평가할 때의 오차 항을 더한
                        크기다.</li>
                    <li><strong>최악의 경우에는 매우 느리다.</strong> Coquelin &amp; Munos(2007)는 UCT의 regret이 트리의 깊이에 대해 이중 지수로
                        커질 수 있음을 보였다.</li>
                    <li><strong>언제든 멈출 수 있다.</strong> 시뮬레이션을 몇 번 했든 그때까지의 통계로 답을 낸다.</li>
                    <li><strong>비용.</strong> 시뮬레이션 한 번에 <InlineMath math="d"/>층에서 <InlineMath math="b"/>개의 수를 비교하느라{" "}
                        <InlineMath math="O(d \cdot b)"/>가 들고, 여기에 rollout이 더해진다. 메모리는 시뮬레이션마다 노드 하나 이하로 늘어난다.</li>
                    <li><strong>모델이 필요하다.</strong> 어느 자리에서든 다시 시작할 수 있어야 한다. 주사위처럼 우연이 끼는 게임이면 chance
                        node를 더해야 한다.</li>
                </ul>}
            />

            <h2>{t("The Algorithm", "알고리즘")}</h2>
            <T
                en={<p>The data structure is a tree whose nodes store a visit count and a sum of results.</p>}
                ko={<p>노드마다 방문 횟수와 결과의 합을 저장하는 트리를 쓴다.</p>}
            />
            <Pseudocode code={PSEUDOCODE}/>
            <T
                en={<ol>
                    <li>Go down while the node is fully expanded. An untried move would have an infinite score, so all moves are tried once
                        before the formula is used.</li>
                    <li>Add a single node. Storing the whole random game would waste memory on positions that are never visited again.</li>
                    <li>Finish the game at random. Rollout positions are not stored.</li>
                    <li>Update the path. The usual bug is the sign: the value in a node must be the result for the player who{" "}
                        <em>chooses</em> that node, which is the opponent of the player to move in it.</li>
                    <li>Return the most visited move. A move with few visits can have a high average by chance, so the average alone is a
                        riskier criterion.</li>
                </ol>}
                ko={<ol>
                    <li>모든 수를 한 번씩 둔 노드에서만 내려간다. 아직 안 둔 수는 점수가 무한대인 셈이므로, 식을 쓰기 전에 모든 수를 한 번씩
                        둔다.</li>
                    <li>노드를 하나만 붙인다. Random rollout 전체를 저장하면 다시 찾지 않을 자리에 메모리를 쓰게 된다.</li>
                    <li>무작위로 끝까지 둔다. Rollout에서 지나간 자리는 저장하지 않는다.</li>
                    <li>지나온 길을 고친다. 부호를 틀리는 버그가 가장 흔하다. 노드에 적는 값은 그 노드를 <em>고르는</em> 쪽의 결과여야 한다. 그
                        노드에서 둘 차례인 쪽의 상대다.</li>
                    <li>가장 많이 방문한 수를 둔다. 방문이 적은 수는 운으로 평균이 높을 수 있어서 평균만 보고 고르면 위험하다.</li>
                </ol>}
            />

            <Proof title={t("When averages converge to a maximum", "평균이 최댓값으로 수렴하는 조건")}>
                <T
                    en={<>
                        <p>
                            Consider one node with finitely many moves and results in [0, 1]. <strong>Assume</strong> that (i) the average
                            result of every move converges to its value <InlineMath math="q_a"/> as the move is repeated, (ii) one move{" "}
                            <InlineMath math="a^*"/> has the strictly largest value, and (iii) the selection rule gives every other move a
                            vanishing share of the visits, <InlineMath math="n_a / n \to 0"/>.
                        </p>
                        <p><strong>Step 1.</strong> The average stored in the node is a weighted mean over its moves:</p>
                        <BlockMath math={AVERAGE}/>
                        <Terms items={[
                            ["\\bar X_n", "average result of the node after n simulations, for the player to move"],
                            ["n_a", "number of them that chose move a; the counts add up to n"],
                            ["\\hat q_a(n_a)", "average result of move a after that many tries"],
                        ]}/>
                        <p>
                            <strong>Step 2.</strong> Subtract <InlineMath math="q_{a^*}"/>, use that the weights sum to 1, and bound
                            differences of numbers in [0, 1] by 1:
                        </p>
                        <BlockMath math={LIMIT}/>
                        <Terms items={[
                            ["a^*, q_{a^*}", "the best move and its value"],
                            ["\\hat q_{a^*}(n_{a^*})", "average result of the best move so far"],
                            ["n_a / n", "share of the visits that went to another move"],
                            ["\\bar X_n", "average stored in the node"],
                        ]}/>
                        <p>
                            <strong>Step 3.</strong> By (iii) the sum vanishes and <InlineMath math="n_{a^*} \to \infty"/>, so the first part
                            vanishes by (i). The average converges to <InlineMath math="\max_a q_a"/>.
                        </p>
                        <p>
                            Applied at every level, starting at the terminal positions, the argument turns averages into minimax values. The
                            open point is assumption (iii). UCB1 guarantees it when the results of an arm are independent with a fixed mean.
                            Inside a tree the mean of an arm drifts while the subtree below it is still learning. Controlling this drift
                            is the hard part of the theorems cited above. Flat Monte Carlo has no tree below the first move, so (i) holds with
                            the value of random play in place of <InlineMath math="q_a"/>, and the limit can be the wrong move.{" "}
                            <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                    ko={<>
                        <p>
                            수가 유한하고 결과가 [0, 1]에 있는 노드 하나를 생각하자. <strong>가정</strong>은 세 가지다. (i) 어떤 수든 되풀이해
                            두면 평균 결과가 그 수의 값 <InlineMath math="q_a"/>로 수렴한다. (ii) 값이 가장 큰 수 <InlineMath math="a^*"/>가
                            하나뿐이다. (iii) 선택 규칙이 나머지 수에 주는 방문 비율은 0으로 간다. 즉 <InlineMath math="n_a / n \to 0"/>이다.
                        </p>
                        <p><strong>1단계.</strong> 노드에 저장된 평균은 수마다의 평균을 가중평균한 것이다.</p>
                        <BlockMath math={AVERAGE}/>
                        <Terms items={[
                            ["\\bar X_n", "시뮬레이션 n번 뒤 노드의 평균 결과. 둘 차례인 쪽에서 본다"],
                            ["n_a", "그중 수 a를 고른 횟수. 모두 더하면 n이다"],
                            ["\\hat q_a(n_a)", "수 a를 그만큼 두었을 때의 평균 결과"],
                        ]}/>
                        <p>
                            <strong>2단계.</strong> <InlineMath math="q_{a^*}"/>를 뺀다. 가중치의 합은 1이고 [0, 1]에 있는 두 수의 차이는 1을
                            넘지 않는다.
                        </p>
                        <BlockMath math={LIMIT}/>
                        <Terms items={[
                            ["a^*, q_{a^*}", "가장 좋은 수와 그 값"],
                            ["\\hat q_{a^*}(n_{a^*})", "가장 좋은 수의 지금까지 평균 결과"],
                            ["n_a / n", "다른 수로 간 방문의 비율"],
                            ["\\bar X_n", "노드에 저장된 평균"],
                        ]}/>
                        <p>
                            <strong>3단계.</strong> (iii)에 따라 합은 0으로 가고 <InlineMath math="n_{a^*} \to \infty"/>이다. 그러면 첫 부분도 (i)에
                            따라 0으로 간다. 따라서 평균은 <InlineMath math="\max_a q_a"/>로 수렴한다.
                        </p>
                        <p>
                            게임이 끝난 자리에서 시작해 한 층씩 올라가며 적용하면 평균이 minimax 값이 된다. 문제는 가정 (iii)이다. Arm의 결과가
                            독립이고 평균이 고정되어 있으면 UCB1이 이를 보장한다. 트리 안에서는 아래쪽 부분 트리가 아직 배우는 중이라 팔의
                            평균이 계속 변한다. 이 변화를 다루는 것이 위에서 인용한 정리들의 어려운 부분이다. Flat Monte Carlo에는 첫 수 아래에
                            트리가 없다. 그래서 (i)의 <InlineMath math="q_a"/>가 random rollout의 값이 되고, 틀린 수로 수렴할 수 있다.{" "}
                            <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                />
            </Proof>

            <h2>Demo</h2>
            <T
                en={<>
                    <p>
                        The first lab searches the position from above, one simulation per frame. On the board you see the share of the visits
                        and the mean score of each move. Below it are the most visited nodes of the tree. Large circles have many visits, teal
                        ones are good for the player who moved there, and orange ones are bad. The latest path is drawn thick. Press{" "}
                        <em>full speed</em> to run all 2,000 simulations quickly.
                    </p>
                    <ul>
                        <li>With the default constant the share of the two correct moves stays near 0.3 for the first 500 simulations and
                            passes one half near 2,000. The estimated score is still below the 0.5 of perfect play then, because the averages
                            contain all the simulations spent on bad moves.</li>
                        <li><code>c = 0.5</code> gets there sooner and ends near 0.9. <code>c = 5</code> keeps spreading its visits and stays
                            near 0.3.</li>
                        <li><code>c = 0</code> never explores. Depending on the seed it settles on a right or a wrong move.</li>
                        <li><code>grow = off</code> is flat Monte Carlo. The share of the correct moves is lower after 2,000 games than after
                            200.</li>
                        <li><code>position = corners</code> is a milder case. Random play again prefers a losing move, but the tree gives most
                            visits to correct moves within a few hundred simulations.</li>
                    </ul>
                </>}
                ko={<>
                    <p>
                        첫 실험대는 위에서 본 자리를 프레임마다 시뮬레이션 한 번씩 search한다. 게임판에는 수마다 방문 비율과 평균 점수가 나온다. 그
                        아래는 많이 방문한 노드만 그린 트리다. 원이 크면 방문이 많은 것이고, 청록은 그 수를 둔 쪽에 유리한 자리, 주황은 불리한
                        자리다. 굵은 선이 방금 지나간 길이다. <em>최대 속도</em>를 누르면 2,000번을 금방 끝낸다.
                    </p>
                    <ul>
                        <li>기본 상수에서는 올바른 두 수의 비율이 처음 500번 동안 0.3 근처에 머물다가 2,000번쯤에 절반을 넘는다.
                            그때도 점수 추정은 완벽한 대국의 0.5보다 낮다. 나쁜 수에 쓴 시뮬레이션이 평균에 모두 들어 있기 때문이다.</li>
                        <li><code>c = 0.5</code>면 더 빨리 바뀌고 0.9 근처에서 끝난다. <code>c = 5</code>면 방문을 계속 고르게 나누어 0.3 근처에
                            머문다.</li>
                        <li><code>c = 0</code>은 exploration을 하지 않는다. Seed에 따라 맞는 수에 굳기도 하고 틀린 수에 굳기도 한다.</li>
                        <li><code>grow = off</code>는 flat Monte Carlo다. 올바른 수의 비율이 200번째보다 2,000번째에 더 낮다.</li>
                        <li><code>position = corners</code>는 더 쉬운 경우다. 여기서도 random rollout은 지는 수를 가장 좋게 보지만, 트리는 수백 번
                            안에 방문 대부분을 올바른 수에 준다.</li>
                    </ul>
                </>}
            />
            <TrainingLab
                slug="mcts" fps={10}
                label={t("UCT on a small board", "작은 게임판의 UCT")}
                xLabel={{en: "simulations", ko: "시뮬레이션"}}
                overrides={{position: "edges"}}
                controls={[
                    {name: "position", values: ["edges", "corners", "empty", "connect4"]},
                    {name: "c", values: [0, 0.5, 1.414, 5]},
                    {name: "grow", values: [true, false]},
                ]}
                charts={[
                    {
                        title: {en: "Share of visits to optimal moves", ko: "optimal move의 방문 비율"}, yRange: [0, 1],
                        series: [{metric: "optimal_visit_fraction", label: {en: "share", ko: "비율"}}],
                    },
                    {
                        title: {en: "Mean score of the most visited move", ko: "가장 많이 방문한 수의 평균 점수"}, yRange: [0, 1],
                        series: [
                            {metric: "value", label: {en: "estimate", ko: "추정"}},
                            {metric: "exact", label: {en: "minimax value", ko: "minimax 값"}, dashed: true},
                        ],
                    },
                ]}
                scene={({frame, params}) => <SearchScene arrays={frame.arrays} position={String(params.position)}/>}
            />
            <T
                en={<p>
                    Here you can play against the search. It starts from nothing at every move and has no knowledge beyond the rules. The
                    right board shows how it distributed its visits before its last move. Compare 10 simulations with 1,000.
                </p>}
                ko={<p>
                    아래에서 MCTS와 직접 둘 수 있다. MCTS는 매번 처음부터 search하고 규칙 말고는 아는 것이 없다. 오른쪽 판은 상대가 마지막 수를 두기
                    전에 방문을 어떻게 나누었는지 보여 준다. 시뮬레이션 10번과 1,000번을 비교해 보면 차이가 보인다.
                </p>}
            />
            <PlayMcts/>

            <h2>Implementation</h2>
            <Source section="model_based" slug="mcts" python={python} typescript={typescript}/>

            <h2>References</h2>
            <ul>
                <li>
                    L. Kocsis, C. Szepesvári,{" "}
                    <a href="https://doi.org/10.1007/11871842_29" target="_blank" rel="noopener noreferrer">
                        <em>Bandit Based Monte-Carlo Planning</em></a>, ECML 2006.
                </li>
                <li>
                    R. Coulom,{" "}
                    <a href="https://doi.org/10.1007/978-3-540-75538-8_7" target="_blank" rel="noopener noreferrer">
                        <em>Efficient Selectivity and Backup Operators in Monte-Carlo Tree Search</em></a>, Computers and Games 2006.
                </li>
                <li>
                    P. Auer, N. Cesa-Bianchi, P. Fischer,{" "}
                    <a href="https://doi.org/10.1023/A:1013689704352" target="_blank" rel="noopener noreferrer">
                        <em>Finite-time Analysis of the Multiarmed Bandit Problem</em></a>, Machine Learning 47, 2002.
                </li>
                <li>
                    P.-A. Coquelin, R. Munos,{" "}
                    <a href="https://arxiv.org/abs/cs/0703062" target="_blank" rel="noopener noreferrer">
                        <em>Bandit Algorithms for Tree Search</em></a>, 2007.
                </li>
                <li>
                    D. Shah, Q. Xie, Z. Xu,{" "}
                    <a href="https://arxiv.org/abs/1902.05213" target="_blank" rel="noopener noreferrer">
                        <em>Non-Asymptotic Analysis of Monte Carlo Tree Search</em></a>, arXiv 2019, revised 2020.
                </li>
                <li>
                    C. Browne et al.,{" "}
                    <a href="https://doi.org/10.1109/TCIAIG.2012.2186810" target="_blank" rel="noopener noreferrer">
                        <em>A Survey of Monte Carlo Tree Search Methods</em></a>, IEEE Transactions on Computational Intelligence and AI in
                    Games 4(1), 2012.
                </li>
            </ul>
        </>
    )
}

export default MctsPage
