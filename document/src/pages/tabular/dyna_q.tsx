import {T, useTr} from "../../libs/i18n";
import {BlockMath, InlineMath} from "../../components/math/Tex";
import Terms from "../../components/math/Terms";
import Proof from "../../components/Proof";
import Pseudocode from "../../components/Pseudocode";
import Source from "../../components/Source";
import TrainingLab from "../../components/lab/TrainingLab";
import {RobotGridScene} from "../../components/lab/scenes";
import {PathsScene} from "../../components/lab/scenes_tabular";
import {GridSpec} from "../../libs/rl/envs/gridworld";
import python from "../../../../python/rl/tabular/dyna_q.py?raw";
import typescript from "../../libs/rl/algorithms/tabular/dyna_q.ts?raw";

const PSEUDOCODE = `Q[s, a] = 0 for every state and action;  Model = empty
s = start
repeat:
    a = epsilon-greedy action for Q[s]
    s', r = environment(s, a)
    Q[s, a] += alpha * (r + gamma * max Q[s'] - Q[s, a])            # 1
    Model[s, a] = (r, s')                                           # 2
    repeat n times:                                                 # 3
        x, u = random pair that has been tried before
        r, x' = Model[x, u]
        Q[x, u] += alpha * (r + gamma * max Q[x'] - Q[x, u])        # 4
    s = s', or start if s' is terminal`

// 바뀌는 미로는 지금의 벽을 프레임으로 받아 그린다.
const MAZE_WIDTH = 9
const mazeGrid = (walls: number[], start: number, goal: number): GridSpec => {
    const cells = walls.map((w, s) => (w ? "#" : s === start ? "S" : s === goal ? "G" : "."))
    const rows = Array.from({length: cells.length / MAZE_WIDTH}, (_, r) =>
        cells.slice(r * MAZE_WIDTH, (r + 1) * MAZE_WIDTH).join(""))
    return {rows, step_reward: 0, goal_reward: 1, pit_reward: 0, pit_terminal: true, slip: 0}
}

const DynaQPage = () => {
    const t = useTr()
    return (
        <>
            <T
                en={<p>
                    Q-learning uses each transition once and throws it away. If a step of the real robot costs a second and an update
                    costs a microsecond, that is a waste. Dyna (Sutton, 1990) remembers what the environment did, replays it as
                    simulated experience, and applies the same Q-learning update to it. Learning from real steps and planning with a
                    model then differ only in where the transition comes from.
                </p>}
                ko={<p>
                    Q-learning은 transition 하나를 한 번 쓰고 버린다. 실제 로봇의 한 스텝에 1초가 걸리고 갱신 한 번에 1마이크로초가 걸린다면
                    아까운 일이다. Dyna(Sutton, 1990)는 환경이 어떻게 반응했는지 기억해 두었다가 simulated experience로 다시 꺼내 똑같은 Q-learning
                    갱신을 한다. 실제 스텝에서 배우는 것과 모델로 planning하는 것은 transition이 어디서 왔는지만 다르다.
                </p>}
            />

            <h2>{t("Planning with a Learned Model", "배운 모델로 planning하기")}</h2>
            <T
                en={<>
                    <p>
                        In a deterministic environment a table can store the last outcome of every pair. This table is the model. After
                        each real step, Dyna-Q picks <InlineMath math="n"/> pairs that were tried before and updates them with the
                        outcome the model returns:
                    </p>
                    <BlockMath math="Q(s, a) \leftarrow Q(s, a) + \alpha\big[\,\hat r + \gamma \max_{a'} Q(\hat s', a') - Q(s, a)\,\big], \qquad (\hat r, \hat s') = M(s, a)"/>
                    <Terms items={[
                        ["M(s, a)", <><strong>new term</strong>: model, the reward and next state last observed for (s, a)</>],
                        ["\\hat r, \\hat s'", "reward and next state returned by the model"],
                        ["Q(s, a)", "table entry, the same table that real experience updates"],
                        ["\\max_{a'} Q(\\hat s', a')", "best value in the next state, 0 if that state is terminal"],
                        ["\\alpha, \\gamma", "step size and discount factor"],
                    ]}/>
                    <p>
                        One-step Q-learning moves a reward back by one state per visit. When the agent reaches the goal for the first
                        time, a single value changes, and the next episode starts with almost no information. With planning, the values spread
                        through all known states while the agent takes its next steps. The number of real steps needed falls, and the
                        amount of computation per step rises.
                    </p>
                    <p>
                        In a stochastic environment the last outcome is not enough. The model would have to store counts and sample from
                        them, or the updates would have to use expectations. The maps on this page are deterministic.
                    </p>
                </>}
                ko={<>
                    <p>
                        환경이 deterministic하면 쌍마다 마지막 결과를 표에 적어 두는 것으로 충분하다. 이 표가 모델이다. Dyna-Q는 실제 스텝을 한 번
                        밟을 때마다 전에 해 본 쌍을 <InlineMath math="n"/>개 골라, 모델이 돌려주는 결과로 갱신한다.
                    </p>
                    <BlockMath math="Q(s, a) \leftarrow Q(s, a) + \alpha\big[\,\hat r + \gamma \max_{a'} Q(\hat s', a') - Q(s, a)\,\big], \qquad (\hat r, \hat s') = M(s, a)"/>
                    <Terms items={[
                        ["M(s, a)", <><strong>새로 추가된 항</strong>. 모델. (s, a)에서 마지막으로 관측한 보상과 다음 상태</>],
                        ["\\hat r, \\hat s'", "모델이 돌려준 보상과 다음 상태"],
                        ["Q(s, a)", "표의 값. 실제 경험으로 갱신하는 것과 같은 표다"],
                        ["\\max_{a'} Q(\\hat s', a')", "다음 상태의 가장 큰 value. terminal state이면 0이다"],
                        ["\\alpha, \\gamma", "step size와 discount factor"],
                    ]}/>
                    <p>
                        한 스텝 Q-learning에서는 보상이 방문할 때마다 한 상태씩만 뒤로 전해진다. 목표에 처음 도착했을 때 바뀌는 값은 하나뿐이고,
                        다음 episode도 거의 아무것도 모르는 채로 시작한다. planning을 하면 agent가 다음 몇 걸음을 걷는 동안 value가 아는 상태
                        전체로 퍼진다. 필요한 실제 스텝은 줄고 스텝당 계산은 늘어난다.
                    </p>
                    <p>
                        환경에 무작위성이 있으면 마지막 결과만으로는 부족하다. 결과마다 횟수를 세어 두고 그 비율로 뽑거나 기댓값으로 갱신해야
                        한다. 이 페이지의 지도는 모두 deterministic하다.
                    </p>
                </>}
            />

            <h2>{t("Prioritized Sweeping", "Prioritized sweeping")}</h2>
            <T
                en={<>
                    <p>
                        Most random planning updates change nothing. Right after the first success only the pairs that lead into an
                        already changed state have a nonzero error. Prioritized sweeping (Moore &amp; Atkeson, 1993; Peng &amp;
                        Williams, 1993) keeps a queue ordered by the size of that error:
                    </p>
                    <BlockMath math="P(s, a) = \big|\,\hat r + \gamma \max_{a'} Q(\hat s', a') - Q(s, a)\,\big|"/>
                    <Terms items={[
                        ["P(s, a)", <><strong>new term</strong>: priority, the change that a full update of (s, a) would make</>],
                        ["\\hat r, \\hat s'", "reward and next state stored in the model for (s, a)"],
                        ["Q", "table of action values"],
                        ["\\gamma", "discount factor"],
                    ]}/>
                    <p>
                        A real step puts its pair into the queue if <InlineMath math="P"/> exceeds a threshold{" "}
                        <InlineMath math="\theta"/>. Planning takes out the pair with the highest priority, updates it, and then checks
                        all known predecessors of its state, because their targets have just changed. Changes run backwards from where
                        something new was learned, and planning stops early when the queue is empty.
                    </p>
                </>}
                ko={<>
                    <p>
                        무작위로 고른 planning 갱신은 대부분 아무것도 바꾸지 않는다. 목표에 처음 도착한 직후에 오차가 0이 아닌 쌍은 방금 값이 바뀐
                        상태로 들어가는 쌍뿐이다. Prioritized sweeping(Moore &amp; Atkeson, 1993; Peng &amp; Williams, 1993)은 이 오차의
                        크기 순서로 정렬한 queue를 둔다.
                    </p>
                    <BlockMath math="P(s, a) = \big|\,\hat r + \gamma \max_{a'} Q(\hat s', a') - Q(s, a)\,\big|"/>
                    <Terms items={[
                        ["P(s, a)", <><strong>새로 추가된 항</strong>. priority. (s, a)를 끝까지 갱신할 때 값이 바뀌는 크기</>],
                        ["\\hat r, \\hat s'", "모델에 저장된 (s, a)의 보상과 다음 상태"],
                        ["Q", "action value 표"],
                        ["\\gamma", "discount factor"],
                    ]}/>
                    <p>
                        실제 스텝에서 나온 쌍은 <InlineMath math="P"/>가 threshold <InlineMath math="\theta"/>보다 크면 queue에 들어간다. planning
                        단계에서는 priority가 가장 높은 쌍을 꺼내 갱신하고, 그 상태로 들어오는 쌍을 모두 확인한다. 이들의 target이 방금
                        바뀌었기 때문이다. 이렇게 하면 변화가 새로운 것을 배운 자리에서 거꾸로 퍼져 나간다. queue가 비면 planning을 일찍 끝낸다.
                    </p>
                </>}
            />

            <h2>{t("Changing Environments and Dyna-Q+", "환경 변화와 Dyna-Q+")}</h2>
            <T
                en={<>
                    <p>
                        A model can be wrong because the world has changed. If the known route is blocked, the agent notices, since the
                        predicted transitions fail. If a shorter route opens elsewhere, nothing contradicts the model, and a nearly
                        greedy agent may never look. Dyna-Q+ gives simulated transitions a bonus for the time since the pair was last
                        tried for real:
                    </p>
                    <BlockMath math="\hat r^{+} = \hat r + \kappa \sqrt{\tau(s, a)}"/>
                    <Terms items={[
                        ["\\hat r^{+}", "reward used in the planning update"],
                        ["\\hat r", "reward stored in the model"],
                        ["\\tau(s, a)", <><strong>new term</strong>: number of real steps since (s, a) was last tried</>],
                        ["\\kappa", <><strong>new term</strong>: weight of the bonus</>],
                    ]}/>
                    <p>
                        The bonus enters <InlineMath math="Q"/> through planning, so the agent plans whole routes to places it has not
                        checked for a long time. Two details follow Sutton &amp; Barto. Actions that were never tried in a visited state
                        are planned as well, and the model assumes that they lead back to the same state with reward 0. If{" "}
                        <InlineMath math="\kappa"/> is too large, the bonus outweighs the real reward and the agent keeps inspecting old
                        corners.
                    </p>
                </>}
                ko={<>
                    <p>
                        세상이 바뀌면 모델은 틀린다. 알던 길이 막히면 예상한 transition이 실패하므로 agent가 곧 알아챈다. 하지만 다른 곳에 더 짧은
                        길이 열리면 모델과 어긋나는 일이 생기지 않는다. greedy에 가까운 agent는 그쪽을 영영 확인하지 않을 수도 있다. Dyna-Q+는
                        simulated transition에 bonus를 준다. 그 쌍을 마지막으로 실제로 해 본 지 오래될수록 bonus가 크다.
                    </p>
                    <BlockMath math="\hat r^{+} = \hat r + \kappa \sqrt{\tau(s, a)}"/>
                    <Terms items={[
                        ["\\hat r^{+}", "planning 갱신에 쓰는 보상"],
                        ["\\hat r", "모델에 저장된 보상"],
                        ["\\tau(s, a)", <><strong>새로 추가된 항</strong>. (s, a)를 마지막으로 실제로 해 본 뒤 지난 스텝 수</>],
                        ["\\kappa", <><strong>새로 추가된 항</strong>. bonus의 가중치</>],
                    ]}/>
                    <p>
                        bonus는 planning을 거쳐 <InlineMath math="Q"/>에 들어간다. 그래서 agent는 오래 확인하지 않은 곳까지 가는 길 전체를
                        planning으로 찾아낸다. 두 가지 세부 사항은 Sutton &amp; Barto를 따랐다. 방문한 상태에서 한 번도 해 보지 않은 행동도 planning에
                        넣고, 그 행동은 보상 0으로 같은 상태에 돌아온다고 가정한다. <InlineMath math="\kappa"/>가 너무 크면 bonus가 실제
                        보상을 압도해서 agent가 오래 방문하지 않은 상태만 확인하러 다닌다.
                    </p>
                </>}
            />

            <h2>{t("Properties and Complexity", "성질과 복잡도")}</h2>
            <T
                en={<ul>
                    <li><strong>Planning converges to the solution of the model</strong> (proof below). This is the optimal solution of
                        the environment only if the model is correct along the relevant paths. Exploration is still required.</li>
                    <li><strong>Sample efficiency.</strong> On the maze with <InlineMath math="\alpha = 1"/>, the greedy path became
                        optimal after 1,829 to 2,145 real steps without planning, after 364 to 551 with{" "}
                        <InlineMath math="n = 10"/>, and after 153 to 313 with <InlineMath math="n = 50"/> (five seeds, checked at the
                        end of each episode).</li>
                    <li><strong>Cost per real step</strong>: <InlineMath math="n + 1"/> updates of <InlineMath math="O(|A|)"/> each. A
                        priority queue adds <InlineMath math="O(\log |S||A|)"/> per operation when it is a heap. The code here scans an
                        array instead, which is simpler and fast enough for small maps.</li>
                    <li><strong>Memory</strong>: <InlineMath math="O(|S||A|)"/> for the table and the same for the model.</li>
                    <li><strong>Relation to experience replay.</strong> With a table of last outcomes, sampling the model is close to
                        sampling old transitions from a buffer. DQN does the latter. A model can in addition answer for states chosen by
                        the planner, and it forgets outdated outcomes when a pair is tried again.</li>
                </ul>}
                ko={<ul>
                    <li><strong>Planning은 모델의 해로 수렴한다</strong>(아래 증명). 이것이 환경의 optimal solution이 되려면 필요한 경로에서 모델이 맞아야 한다.
                        그래서 exploration은 여전히 필요하다.</li>
                    <li><strong>Sample efficiency.</strong> 미로에서 <InlineMath math="\alpha = 1"/>일 때 greedy 경로가 최적이 되기까지 필요한 실제
                        스텝은 planning이 없으면 1,829~2,145, <InlineMath math="n = 10"/>이면 364~551, <InlineMath math="n = 50"/>이면
                        153~313이었다(seed 다섯 개, episode가 끝날 때마다 확인).</li>
                    <li><strong>실제 스텝당 비용</strong>: <InlineMath math="O(|A|)"/>짜리 갱신 <InlineMath math="n + 1"/>번이다. priority
                        queue를 heap으로 만들면 연산마다 <InlineMath math="O(\log |S||A|)"/>가 더 든다. 여기 코드는 매번 배열 전체를
                        훑는다. 더 단순하고 작은 지도에서는 충분히 빠르다.</li>
                    <li><strong>메모리</strong>: 표에 <InlineMath math="O(|S||A|)"/>, 모델에도 그만큼 든다.</li>
                    <li><strong>experience replay와의 관계.</strong> 마지막 결과만 적는 모델에서 sample을 뽑는 것은 buffer에서 오래된 transition을 뽑는
                        것과 비슷하다. DQN이 뒤의 방법을 쓴다. 모델은 여기에 더해 planning하는 쪽이 고른 상태에 대해서도 답할 수 있고, 같은
                        쌍을 다시 해 보면 낡은 결과를 잊는다.</li>
                </ul>}
            />

            <h2>{t("The Algorithm", "알고리즘")}</h2>
            <T
                en={<p>
                    Dyna-Q is Q-learning with two additions, a table for the model and an inner loop over it.
                </p>}
                ko={<p>
                    Dyna-Q는 Q-learning에 모델을 적는 표와 그 표를 도는 안쪽 루프를 더한 것이다.
                </p>}
            />
            <Pseudocode code={PSEUDOCODE}/>
            <T
                en={<ol>
                    <li>Direct learning from the real transition: ordinary Q-learning.</li>
                    <li>Record the outcome. The model must also store whether the step ended the episode. Without it, planning bootstraps
                        from a terminal state.</li>
                    <li>Plan. In the code a visited state is drawn first and then one of the actions tried there. Prioritized sweeping
                        replaces this draw by the head of the queue, and spends the update of line 1 there too, so that both variants
                        have the same budget of <InlineMath math="n + 1"/> updates.</li>
                    <li>Apply the same update to the simulated transition. For Dyna-Q+ the bonus is added to <code>r</code> here and
                        only here. Added in line 1 as well, it would reward the agent for the action it has just taken.</li>
                </ol>}
                ko={<ol>
                    <li>실제 transition에서 바로 배운다. 평범한 Q-learning이다.</li>
                    <li>결과를 기록한다. 그 스텝에서 episode가 끝났는지도 함께 저장해야 한다. 빠뜨리면 planning할 때 terminal state에서 bootstrap하게
                        된다.</li>
                    <li>planning을 한다. 코드에서는 방문한 상태를 먼저 뽑고, 거기서 해 본 행동 하나를 뽑는다. prioritized sweeping은 이 대신 queue의
                        맨 앞을 꺼낸다. 1번 줄의 갱신도 queue에서 처리하므로 두 방법 모두 갱신 예산은 <InlineMath math="n + 1"/>번이다.</li>
                    <li>simulated transition에 같은 갱신을 한다. Dyna-Q+의 bonus는 여기서만 <code>r</code>에 더한다. 1번 줄에도 더하면 방금 한 행동에
                        보상을 주는 셈이 된다.</li>
                </ol>}
            />

            <Proof title={t("Planning converges to the optimal values of the model", "Planning은 모델의 optimal value로 수렴한다")}>
                <T
                    en={<>
                        <p>
                            Assume a fixed deterministic model over a finite set <InlineMath math="K"/> of known pairs, step size{" "}
                            <InlineMath math="\alpha = 1"/>, <InlineMath math="\gamma < 1"/>, and random planning that gives every known
                            pair a positive probability. No real step happens meanwhile, and unknown pairs keep their values.
                        </p>
                        <p>
                            <strong>Step 1.</strong> Let <InlineMath math="\hat q"/> satisfy{" "}
                            <InlineMath math="\hat q(s,a) = \hat r + \gamma \max_{a'} \hat q(\hat s', a')"/> on{" "}
                            <InlineMath math="K"/> and equal the fixed values elsewhere. It exists and is unique, because the right-hand
                            side is a contraction. An update of one known pair gives
                        </p>
                        <BlockMath math="|Q_{\text{new}}(s,a) - \hat q(s,a)| = \gamma\,\Big|\max_{a'} Q(\hat s', a') - \max_{a'} \hat q(\hat s', a')\Big| \le \gamma\, \lVert Q - \hat q \rVert_\infty"/>
                        <Terms items={[
                            ["Q_{\\text{new}}", "table after the update of the pair (s, a)"],
                            ["\\hat q", "optimal values of the learned model"],
                            ["\\hat r, \\hat s'", "outcome stored in the model"],
                            ["\\lVert \\cdot \\rVert_\\infty", "largest absolute entry"],
                            ["\\gamma", "discount factor, here below 1"],
                        ]}/>
                        <p>
                            <strong>Step 2.</strong> The other entries do not change, so the largest error never grows. Once every known pair
                            has been updated at least once, the largest error is at most <InlineMath math="\gamma"/> times what it was
                            before.
                        </p>
                        <p>
                            <strong>Step 3.</strong> With probability 1, random planning completes infinitely many such rounds. After{" "}
                            <InlineMath math="m"/> rounds the error is at most <InlineMath math="\gamma^m"/> times the initial one, which
                            tends to 0. <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                    ko={<>
                        <p>
                            모델은 고정되어 있고 deterministic하며, 아는 쌍의 유한한 집합 <InlineMath math="K"/> 위에 있다고 가정한다. step size는{" "}
                            <InlineMath math="\alpha = 1"/>, <InlineMath math="\gamma < 1"/>이고, 무작위 planning은 아는 쌍을 모두 양의 확률로
                            뽑는다. 그동안 실제 스텝은 없고, 모르는 쌍의 값은 그대로다.
                        </p>
                        <p>
                            <strong>1단계.</strong> <InlineMath math="\hat q"/>를 <InlineMath math="K"/>에서는{" "}
                            <InlineMath math="\hat q(s,a) = \hat r + \gamma \max_{a'} \hat q(\hat s', a')"/>을 만족하고 그 밖에서는 고정된
                            값과 같은 표라고 하자. 우변이 contraction이므로 이런 표는 하나만 존재한다. 아는 쌍 하나를 갱신하면 다음이 성립한다.
                        </p>
                        <BlockMath math="|Q_{\text{new}}(s,a) - \hat q(s,a)| = \gamma\,\Big|\max_{a'} Q(\hat s', a') - \max_{a'} \hat q(\hat s', a')\Big| \le \gamma\, \lVert Q - \hat q \rVert_\infty"/>
                        <Terms items={[
                            ["Q_{\\text{new}}", "쌍 (s, a)를 갱신한 뒤의 표"],
                            ["\\hat q", "배운 모델의 optimal value"],
                            ["\\hat r, \\hat s'", "모델에 저장된 결과"],
                            ["\\lVert \\cdot \\rVert_\\infty", "절댓값이 가장 큰 원소"],
                            ["\\gamma", "discount factor. 여기서는 1보다 작다"],
                        ]}/>
                        <p>
                            <strong>2단계.</strong> 다른 값은 바뀌지 않으므로 최대 오차는 커지지 않는다. 아는 쌍을 모두 한 번 이상 갱신하고 나면
                            최대 오차는 그전의 <InlineMath math="\gamma"/>배 이하다.
                        </p>
                        <p>
                            <strong>3단계.</strong> 무작위 planning은 확률 1로 이런 바퀴를 무한히 많이 돈다. <InlineMath math="m"/>바퀴 뒤의 오차는
                            처음의 <InlineMath math="\gamma^m"/>배를 넘지 않으므로 0으로 간다. <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                />
            </Proof>

            <h2>Demo</h2>
            <T
                en={<>
                    <p>
                        <strong>Fixed maze.</strong> Watch the moment after the goal is reached for the first or second time. Without
                        planning the colors creep back one cell per visit. With <code>planning</code> = 10 most of the maze is colored
                        after a few episodes. Then turn on <code>prioritized</code> and compare the number of updates. In five
                        runs with <code>planning</code> = 10 the shortest path took 457 to 1,633 updates instead of 4,004 to 6,061,
                        and the count grows more slowly once the queue starts running empty.
                    </p>
                </>}
                ko={<>
                    <p>
                        <strong>바뀌지 않는 미로.</strong> 목표에 한두 번 도착한 직후에 차이가 가장 뚜렷하다. planning이 없으면 색이 방문할 때마다 한 칸씩만
                        번진다. <code>planning</code>이 10이면 episode 몇 번 만에 미로 대부분에 색이 찬다. 그다음{" "}
                        <code>prioritized</code>를 켜고 갱신 횟수를 비교할 수 있다. <code>planning</code> = 10으로 다섯 번 돌렸을 때 최단 경로를
                        찾기까지 든 갱신이 4,004~6,061번에서 457~1,633번으로 줄었다. queue가 비기 시작하면 횟수가 늘어나는 속도도 느려진다.
                    </p>
                </>}
            />
            <TrainingLab
                slug="dyna_q" fps={4} editableGrid
                label={t("Dyna-Q in a fixed maze", "바뀌지 않는 미로의 Dyna-Q")}
                xLabel={{en: "episode", ko: "episode"}}
                controls={[
                    {name: "grid", values: ["maze", "open", "cliff"]},
                    {name: "planning", values: [0, 5, 10, 50]},
                    {name: "prioritized", values: [false, true]},
                    {name: "alpha", values: [0.5, 1]},
                ]}
                charts={[
                    {
                        title: {en: "Steps per episode", ko: "episode별 스텝 수"},
                        series: [{metric: "steps", label: {en: "steps", ko: "스텝"}}],
                    },
                    {
                        title: {en: "Updates so far", ko: "누적 갱신 횟수"},
                        series: [{metric: "updates", label: {en: "updates", ko: "갱신"}}],
                    },
                ]}
                scene={({frame, grid, onToggleWall}) => grid && (
                    <RobotGridScene grid={grid} q={frame.arrays.q} walks={[{states: frame.arrays.path}]}
                                    onToggleWall={onToggleWall}/>
                )}
            />
            <T
                en={<>
                    <p>
                        <strong>Changing maze.</strong> Two groups of 10 agents learn in a maze whose walls move once. The curves show the
                        cumulative reward, which is the number of times the goal was reached. The lines on the map are the greedy paths of
                        the first agent of each group.
                    </p>
                    <ul>
                        <li><code>shortcut</code>: after 3,000 steps a second opening appears on the right. In all five runs the Dyna-Q
                            agent on the map still took the old route of 16 moves at the end, and the Dyna-Q+ agent used the new one with 10
                            moves. The mean reward after 6,000 steps was 284 to 304 for Dyna-Q and 362 to 365 for Dyna-Q+.</li>
                        <li><code>blocked</code>: after 1,000 steps the opening on the right closes and one on the left opens. Dyna-Q+ finds
                            it soon. Dyna-Q first has to unlearn the old route by bumping into the wall. After 3,000 steps the means were 54
                            to 83 and 161 to 166.</li>
                        <li><code>kappa</code> = 0.003 is too much. In all runs of both mazes Dyna-Q+ then collected far less than Dyna-Q.
                            With <code>kappa</code> = 0.0001 it no longer found the shortcut within 6,000 steps.</li>
                    </ul>
                </>}
                ko={<>
                    <p>
                        <strong>바뀌는 미로.</strong> agent 10개씩 두 그룹이 도중에 벽이 한 번 바뀌는 미로에서 배운다. 그래프는 누적 보상이고,
                        목표에 도착한 횟수와 같다. 지도의 선은 그룹마다 첫 agent의 greedy 경로다.
                    </p>
                    <ul>
                        <li><code>shortcut</code>: 3,000스텝 뒤 오른쪽에 통로가 하나 더 열린다. 다섯 번 모두 지도에 보이는 Dyna-Q agent는
                            끝까지 16걸음짜리 옛길로 다녔고, Dyna-Q+ agent는 10걸음짜리 새 길을 썼다. 6,000스텝 뒤 평균 보상은 Dyna-Q가 284~304,
                            Dyna-Q+가 362~365였다.</li>
                        <li><code>blocked</code>: 1,000스텝 뒤 오른쪽 통로가 막히고 왼쪽이 열린다. Dyna-Q+는 곧 새 통로를 찾는다. Dyna-Q는 벽에
                            부딪히면서 옛길의 value를 먼저 지워야 한다. 3,000스텝 뒤 평균 보상은 54~83과 161~166이었다.</li>
                        <li><code>kappa</code>를 0.003으로 올리면 지나치다. 두 미로 모두, 모든 실행에서 Dyna-Q+의 보상이 Dyna-Q보다 훨씬
                            적었다. 0.0001로 낮추면 6,000스텝 안에 지름길을 찾지 못했다.</li>
                    </ul>
                </>}
            />
            <TrainingLab
                slug="dyna_q" fps={8} overrides={{task: "shortcut", planning: 50}}
                label={t("Dyna-Q and Dyna-Q+ in a maze that changes", "바뀌는 미로의 Dyna-Q와 Dyna-Q+")}
                xLabel={{en: "environment steps", ko: "환경 스텝"}}
                controls={[
                    {name: "task", values: ["shortcut", "blocked"]},
                    {name: "kappa", values: [0.0001, 0.001, 0.003]},
                    {name: "planning", values: [10, 50]},
                ]}
                charts={[{
                    title: {en: "Cumulative reward, mean of 10 agents", ko: "누적 보상 (agent 10개 평균)"},
                    series: [
                        {metric: "reward_dyna_q", label: {en: "Dyna-Q", ko: "Dyna-Q"}},
                        {metric: "reward_dyna_q_plus", label: {en: "Dyna-Q+", ko: "Dyna-Q+"}},
                    ],
                }]}
                scene={({frame}) => (
                    <PathsScene grid={mazeGrid(frame.arrays.walls, frame.arrays.path_dyna_q[0], MAZE_WIDTH - 1)} paths={[
                        {states: frame.arrays.path_dyna_q, color: "var(--accent)", label: "Dyna-Q"},
                        {states: frame.arrays.path_dyna_q_plus, color: "var(--accent-2)", label: "Dyna-Q+"},
                    ]}/>
                )}
            />

            <h2>Implementation</h2>
            <Source section="tabular" slug="dyna_q" python={python} typescript={typescript}/>

            <h2>References</h2>
            <ul>
                <li>
                    R. S. Sutton,{" "}
                    <a href="https://doi.org/10.1016/B978-1-55860-141-3.50030-4" target="_blank" rel="noopener noreferrer">
                        <em>Integrated Architectures for Learning, Planning, and Reacting Based on Approximating Dynamic
                            Programming</em></a>, ICML 1990.
                </li>
                <li>
                    A. W. Moore, C. G. Atkeson,{" "}
                    <a href="https://doi.org/10.1007/BF00993104" target="_blank" rel="noopener noreferrer">
                        <em>Prioritized Sweeping: Reinforcement Learning with Less Data and Less Time</em></a>,
                    Machine Learning 13, 1993.
                </li>
                <li>
                    J. Peng, R. J. Williams,{" "}
                    <a href="https://doi.org/10.1177/105971239300100403" target="_blank" rel="noopener noreferrer">
                        <em>Efficient Learning and Planning Within the Dyna Framework</em></a>, Adaptive Behavior 1(4), 1993.
                </li>
                <li>
                    R. S. Sutton, A. G. Barto,{" "}
                    <a href="http://incompleteideas.net/book/the-book-2nd.html" target="_blank" rel="noopener noreferrer">
                        <em>Reinforcement Learning: An Introduction</em></a>, 2nd ed., MIT Press, 2018. Sections 8.2–8.4.
                </li>
            </ul>
        </>
    )
}

export default DynaQPage
