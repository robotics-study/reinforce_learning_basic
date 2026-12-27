import {ReactNode} from "react";
import {T, useTr} from "../../libs/i18n";
import {useAlgoNav} from "../../libs/nav";
import {BlockMath} from "../../components/math/Tex";
import Terms from "../../components/math/Terms";
import {AgentLoop} from "../../components/lab/scenes_foundations";

const OBJECTIVE = "\\pi_* \\in \\arg\\max_\\pi\\; \\mathbb{E}_\\pi\\big[R_1 + \\gamma R_2 + \\gamma^2 R_3 + \\cdots\\big]"

const FoundationsIntro = () => {
    const t = useTr()
    const {go} = useAlgoNav()
    const page = (slug: string, children: ReactNode) => (
        <button type="button" className="text-[var(--accent)] hover:underline text-left" onClick={() => go(slug)}>
            {children}
        </button>
    )
    return (
        <>
            <T
                en={<p>
                    Reinforcement learning is about choosing actions when nobody says which action is right. A supervised learner gets
                    the correct answer for every example. A robot that learns to walk only gets a number that says how well things
                    went, often long after the action that caused it, and it sees only the consequences of what it actually did. This
                    section states the problem precisely and solves it in the two cases where that can be done almost completely: when
                    there is a single state, and when the environment is fully known.
                </p>}
                ko={<p>
                    강화학습은 어떤 행동이 옳은지 아무도 알려 주지 않을 때 행동을 고르는 문제를 다룬다. supervised learning에서는 예제마다 정답이 있다.
                    걷기를 배우는 로봇은 결과가 얼마나 좋았는지를 나타내는 숫자만 받는다. 그 숫자는 원인이 된 행동보다 한참 늦게 나올 때가 많고,
                    실제로 한 행동의 결과만 볼 수 있다. 이 대분류에서는 문제를 정확히 정의하고, 거의 완전하게 풀 수 있는 두 경우를 푼다. 상태가
                    하나뿐인 경우와 환경을 완전히 아는 경우다.
                </p>}
            />

            <h2>{t("The Agent and the Environment", "agent와 환경")}</h2>
            <T
                en={<p>
                    The learner is called the <strong>agent</strong> and everything outside it the <strong>environment</strong>. They
                    interact in discrete time steps. The agent sees the state and picks an action according to its{" "}
                    <strong>policy</strong>. The environment returns a reward and the next state, and the loop repeats.
                </p>}
                ko={<p>
                    배우는 쪽을 <strong>agent</strong>, 그 바깥의 모든 것을 <strong>환경</strong>이라고 한다. 둘은 이산 시간 스텝마다
                    상호작용한다. agent는 상태를 보고 <strong>정책</strong>에 따라 행동을 고른다. 환경은 보상과 다음 상태를 돌려주고, 이 과정이
                    되풀이된다.
                </p>}
            />
            <AgentLoop/>
            <T
                en={<>
                    <p>
                        The border between the two is drawn where control ends. For a mobile robot that learns to navigate, the motors,
                        the battery, and the wheel slip belong to the environment, even though they sit inside the robot. The state might
                        be its pose and velocity, the action a velocity command, and the reward −1 per second until it arrives and −100
                        for a collision. The reward says <em>what</em> we want. How to get it is for the agent to find out.
                    </p>
                    <p>One run until the task ends is an <strong>episode</strong>. The goal is a policy with the largest expected sum of
                        rewards:</p>
                    <BlockMath math={OBJECTIVE}/>
                    <Terms items={[
                        ["\\pi, \\pi_*", "a policy, and an optimal one"],
                        ["R_1, R_2, \\ldots", "rewards after the first, second, … action"],
                        ["\\gamma", "discount factor between 0 and 1: later rewards count less"],
                        ["\\mathbb{E}_\\pi", "average over everything random when the agent follows π"],
                    ]}/>
                </>}
                ko={<>
                    <p>
                        둘의 경계는 마음대로 바꿀 수 있는 것과 없는 것 사이에 긋는다. 주행을 배우는 이동 로봇이라면 모터, 배터리, 바퀴의
                        미끄러짐은 로봇 몸체 안에 있어도 환경에 속한다. 상태는 로봇의 자세와 속도, 행동은 속도 명령으로 잡을 수 있다. 보상은
                        도착할 때까지 1초마다 −1, 충돌하면 −100으로 정할 수 있다. 보상은 <em>무엇</em>을 원하는지만 말한다. 어떻게 얻는지는
                        agent가 찾아야 한다.
                    </p>
                    <p>과제가 끝날 때까지의 실행 한 번을 <strong>episode</strong>라고 한다. 목표는 보상의 합의 기댓값이 가장 큰 정책이다.</p>
                    <BlockMath math={OBJECTIVE}/>
                    <Terms items={[
                        ["\\pi, \\pi_*", "정책과 optimal policy"],
                        ["R_1, R_2, \\ldots", "첫째, 둘째, … 행동 뒤에 받는 보상"],
                        ["\\gamma", "0과 1 사이의 discount factor. 늦게 받는 보상을 작게 센다"],
                        ["\\mathbb{E}_\\pi", "agent가 π를 따를 때 생기는 모든 무작위성에 대한 평균"],
                    ]}/>
                </>}
            />

            <h2>{t("Why the Problem Is Hard", "이 문제가 어려운 이유")}</h2>
            <T
                en={<ul>
                    <li><strong>Exploration.</strong> The agent learns only about the actions it tries. Trying more costs reward now, trying
                        less may miss something better.</li>
                    <li><strong>Delayed consequences.</strong> A reward may be due to an action taken many steps earlier. Deciding which
                        actions deserve the credit is the credit assignment problem.</li>
                    <li><strong>Large state spaces.</strong> A camera image has more possible values than any table can hold, so the agent
                        has to generalize from the states it has seen.</li>
                </ul>}
                ko={<ul>
                    <li><strong>Exploration.</strong> agent는 해 본 행동에 대해서만 배운다. 많이 시도하면 당장의 보상을 잃고, 적게 시도하면 더 좋은
                        행동을 놓칠 수 있다.</li>
                    <li><strong>늦게 나타나는 결과.</strong> 지금 받은 보상이 여러 스텝 전의 행동 덕분일 수 있다. 어떤 행동의 공인지 정하는 일을
                        credit assignment 문제라고 한다.</li>
                    <li><strong>큰 상태 공간.</strong> 카메라 영상이 가질 수 있는 값은 어떤 표에도 다 적을 수 없다. 겪어 본 상태에서 배운 것을
                        처음 보는 상태로 일반화해야 한다.</li>
                </ul>}
            />

            <h2>{t("Pages in This Section", "이 대분류의 페이지")}</h2>
            <T
                en={<>
                    <p>The three pages separate these difficulties. Read them in order if the subject is new to you.</p>
                    <table>
                        <thead><tr><th>Page</th><th>States</th><th>Environment</th><th>Question</th></tr></thead>
                        <tbody>
                        <tr><td>{page("bandit", "Multi-Armed Bandits")}</td><td>one</td><td>unknown</td><td>How much should be explored, and what does it cost?</td></tr>
                        <tr><td>{page("mdp", "MDPs and Bellman Equations")}</td><td>many</td><td>known</td><td>What is a policy worth, and when is it optimal?</td></tr>
                        <tr><td>{page("dynamic_programming", "Dynamic Programming")}</td><td>many</td><td>known</td><td>How is an optimal policy computed?</td></tr>
                        </tbody>
                    </table>
                    <p>
                        The rest of the site mostly treats many states and an unknown environment. Tabular methods replace the known
                        probabilities by samples. Value-based and policy gradient methods replace the table by a neural network. They build
                        on the value functions of the MDP page and on the two steps of dynamic programming, policy evaluation and policy
                        improvement.
                    </p>
                </>}
                ko={<>
                    <p>세 페이지는 이 어려움을 하나씩 떼어 다룬다. 처음 배운다면 순서대로 읽는 것이 좋다.</p>
                    <table>
                        <thead><tr><th>페이지</th><th>상태</th><th>환경</th><th>다루는 질문</th></tr></thead>
                        <tbody>
                        <tr><td>{page("bandit", "Multi-Armed Bandit")}</td><td>하나</td><td>모름</td><td>exploration을 얼마나 해야 하고, 그 비용은 얼마인가?</td></tr>
                        <tr><td>{page("mdp", "MDP와 Bellman equation")}</td><td>여럿</td><td>앎</td><td>정책의 value는 얼마이고, 언제 최적인가?</td></tr>
                        <tr><td>{page("dynamic_programming", "Dynamic Programming")}</td><td>여럿</td><td>앎</td><td>optimal policy는 어떻게 계산하는가?</td></tr>
                        </tbody>
                    </table>
                    <p>
                        사이트의 나머지는 주로 상태가 많고 환경을 모르는 경우를 다룬다. tabular 방법은 확률 대신 sample을 쓴다. value-based 방법과
                        policy gradient는 표 대신 신경망을 쓴다. 이 방법들은 MDP 페이지의 value function과, dynamic programming의 두 단계인 policy evaluation과
                        policy improvement를 바탕으로 한다.
                    </p>
                </>}
            />

            <h2>{t("Background and Demos", "배경 지식과 데모")}</h2>
            <T
                en={<>
                    <p>
                        You need expectations and conditional probability, matrices, and enough programming to read a loop. Proofs are folded
                        and can be skipped on a first reading. Every formula is followed by a list of its symbols, and the{" "}
                        {page("mdp", "MDP page")} has a table of the notation.
                    </p>
                    <p>
                        The demo on each page runs the algorithm in your browser when you press Train. You can change the parameters and the
                        random seed. In the grid worlds, <code>S</code> is the start and <code>G</code> the goal, red cells are pits, and
                        clicking a free cell turns it into a wall.
                    </p>
                </>}
                ko={<>
                    <p>
                        기댓값과 조건부 확률, 행렬, 그리고 반복문을 읽을 수 있을 정도의 프로그래밍 지식이 필요하다. 증명은 접혀 있으니 처음
                        읽을 때는 건너뛰어도 된다. 모든 수식 아래에 기호 설명이 있고, {page("mdp", "MDP 페이지")}에 기호표가 있다.
                    </p>
                    <p>
                        각 페이지의 데모는 학습 버튼을 누르면 브라우저에서 알고리즘을 직접 실행한다. 파라미터와 seed를 바꿀 수 있다. grid world에서 <code>S</code>는 출발점, <code>G</code>는 목표이고 빨간 칸은 함정이다. 빈 칸을 누르면 벽이 된다.
                    </p>
                </>}
            />
        </>
    )
}

export default FoundationsIntro
