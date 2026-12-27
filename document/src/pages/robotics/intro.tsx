import {Link} from "react-router-dom";
import {T, useTr} from "../../libs/i18n";

const RoboticsIntro = () => {
    const t = useTr()
    return (
        <>
            <T
                en={<p>
                    The earlier sections used small tasks so that one idea could be seen at a time. Here the same ideas control a
                    robots with twelve or more motors, whose feet hit and leave the ground many times per second. The robots are simulated in
                    three dimensions while the page is open.
                </p>}
                ko={<p>
                    앞의 대분류에서는 개념을 하나씩 보려고 작은 과제를 썼다. 여기서는 같은 개념으로 모터가 열두 개 이상 달린 로봇을 움직인다. 발은
                    1초에도 몇 번씩 땅을 딛고 뗀다. 로봇은 페이지를 열어 둔 동안 3차원으로 시뮬레이션된다.
                </p>}
            />
            <h2>{t("Why Walking Is Difficult", "보행이 어려운 이유")}</h2>
            <T
                en={<ul>
                    <li><strong>The trunk has no motor.</strong> Six degrees of freedom, the position and orientation of
                        the trunk, can only be moved by pushing the feet against the ground.</li>
                    <li><strong>Contacts switch.</strong> The equations of motion change whenever a foot lands or lifts, so a small
                        change of the policy can change the outcome of a rollout completely.</li>
                    <li><strong>A mistake ends the attempt.</strong> After a fall there is nothing more to learn from that
                        rollout.</li>
                    <li><strong>The reward does not describe the motion.</strong> It says how fast to move, not which leg to lift.
                        Standing still can be a tempting local optimum.</li>
                </ul>}
                ko={<ul>
                    <li><strong>몸통에는 모터가 없다.</strong> 몸통의 위치와 자세를 정하는 6 DoF는 발로 땅을 밀어야만 움직인다.</li>
                    <li><strong>접촉이 바뀐다.</strong> 발이 닿거나 떨어질 때마다 운동 방정식이 달라진다. 그래서 정책을 조금만 바꿔도
                        rollout의 결과가 완전히 달라질 수 있다.</li>
                    <li><strong>실수하면 거기서 끝난다.</strong> 넘어진 뒤에는 그 rollout에서 더 배울 것이 없다.</li>
                    <li><strong>보상은 동작을 알려 주지 않는다.</strong> 얼마나 빨리 가야 하는지만 말하고, 어느 다리를 들어야 하는지는 말하지
                        않는다. 가만히 서 있는 것이 그럴듯한 local optimum이 되기도 한다.</li>
                </ul>}
            />
            <h2>{t("The Simulator", "시뮬레이터")}</h2>
            <T
                en={<p>
                    MuJoCo solves the joint and contact forces every 4 ms. The version compiled to WebAssembly runs inside the page
                    and simulates the Go2 more than a hundred times faster than real time on a laptop. The masses, joint limits and
                    torque limits are those of the public Go2 model. The file is about 6 MB and is downloaded only when a demo needs
                    it.
                </p>}
                ko={<p>
                    MuJoCo는 4 ms마다 관절의 힘과 접촉력을 푼다. WebAssembly로 빌드한 버전이 페이지 안에서 돌고, 노트북에서 Go2를 실제
                    시간보다 백 배 넘게 빠르게 시뮬레이션한다. 질량, 관절의 가동 범위, 토크 한계는 공개된 Go2 모델의 값이다. 파일이 약 6 MB라서
                    데모에 필요할 때만 받는다.
                </p>}
            />
            <h2>{t("Methods Used for Legged Robots", "다리 로봇에 쓰는 방법")}</h2>
            <T
                en={<p>
                    <Link to="/algo/go2_walk">Go2 Walking with ARS</Link> uses a small linear policy and random search, which is enough
                    for a quadruped on flat ground and fits in a browser. A humanoid falls much more easily.{" "}
                    <Link to="/algo/g1_walk">G1 Humanoid Walking with PPO</Link> uses a neural network, hundreds of simulated robots
                    and <Link to="/algo/ppo">PPO</Link>, which is also the usual choice in research. For a real robot,{" "}
                    <Link to="/algo/domain_randomization">domain randomization</Link> is added so that the policy tolerates the
                    differences between simulation and hardware.
                </p>}
                ko={<p>
                    <Link to="/algo/go2_walk">ARS로 배우는 Go2 보행</Link>에서는 작은 선형 정책과 random search를 쓴다. 사족보행 로봇이
                    평지를 걷는 데에는 이것으로 충분하고 브라우저에서도 돌아간다. 휴머노이드는 훨씬 쉽게 넘어진다.{" "}
                    <Link to="/algo/g1_walk">PPO로 배운 G1 휴머노이드 보행</Link>에서는 신경망과 시뮬레이션 로봇 수백 대,{" "}
                    <Link to="/algo/ppo">PPO</Link>를 쓴다. 연구에서도 보통 이렇게 한다. 실제 로봇에 올릴 때는 시뮬레이션과 다른 점을 견디도록{" "}
                    <Link to="/algo/domain_randomization">domain randomization</Link>을 더한다.
                </p>}
            />
        </>
    )
}

export default RoboticsIntro
