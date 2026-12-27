import {T, useTr} from "../../libs/i18n";
import {BlockMath, InlineMath} from "../../components/math/Tex";
import Terms from "../../components/math/Terms";
import {useAlgoNav} from "../../libs/nav";

/** 기록된 두 trajectory가 가운데에서 만나는 그림. 이어 붙인 경로는 어느 기록에도 없다. */
const StitchingFigure = ({labels}: { labels: { first: string; second: string; joined: string; bad: string } }) => (
    <svg viewBox="0 0 640 230" className="w-full max-w-2xl mx-auto my-4" role="img" aria-label={labels.joined}>
        <g fill="none" strokeWidth={3} strokeLinecap="round" strokeLinejoin="round">
            <path d="M70 190 C170 185 220 119 310 119 S460 125 560 185" className="stroke-amber-500"/>
            <path d="M70 45 C170 50 220 114 310 114 S460 105 560 45" className="stroke-sky-500"/>
            <path d="M70 201 C176 196 224 127 312 127 S464 116 567 57" className="stroke-emerald-500"
                  strokeDasharray="3 8" strokeWidth={4}/>
        </g>
        <g className="fill-current" fontSize={14}>
            <circle cx={70} cy={194} r={6}/>
            <text x={48} y={199} textAnchor="end">S</text>
            <circle cx={562} cy={49} r={6}/>
            <text x={580} y={54}>G</text>
            <text x={572} y={194} fontSize={13}>{labels.bad}</text>
            <circle cx={311} cy={117} r={5}/>
        </g>
        <g fontSize={13}>
            <line x1={70} y1={220} x2={94} y2={220} strokeWidth={3} className="stroke-amber-500"/>
            <text x={100} y={224} className="fill-current">{labels.first}</text>
            <line x1={240} y1={220} x2={264} y2={220} strokeWidth={3} className="stroke-sky-500"/>
            <text x={270} y={224} className="fill-current">{labels.second}</text>
            <line x1={410} y1={220} x2={434} y2={220} strokeWidth={4} strokeDasharray="3 8" className="stroke-emerald-500"/>
            <text x={440} y={224} className="fill-current">{labels.joined}</text>
        </g>
    </svg>
)

const OfflineIntro = () => {
    const t = useTr()
    const {go} = useAlgoNav()
    const link = (slug: string, text: string) => <a className="cursor-pointer" onClick={() => go(slug)}>{text}</a>
    return (
        <>
            <T
                en={<p>
                    The agents of the previous sections improve by trying things out. On a real robot every trial takes time and a
                    bad one breaks something, while logs of past runs or of a human operator are often available.
                    The methods here learn from such a fixed dataset. They differ in what they expect from the data: a good
                    demonstrator, or only rewards that tell good parts from bad ones.
                </p>}
                ko={<p>
                    앞의 대분류에서 본 agent는 직접 해 보면서 나아진다. 실제 로봇은 한 번 해 보는 데 시간이 들고, 잘못하면 부서진다. 반면 예전 실행이나 사람이 조종한 기록은 이미 있는 경우가 많다. 이 대분류의 방법들은 그렇게 고정된 데이터에서 배운다. 데이터에 바라는
                    것은 방법마다 다르다. 잘하는 사람의 demonstration이 필요한 방법도 있고, 좋은 부분과 나쁜 부분을 가려 주는 보상만 있으면 되는 방법도
                    있다.
                </p>}
            />

            <h2>{t("Learning from a Fixed Dataset", "고정된 데이터에서 배우기")}</h2>
            <T
                en={<>
                    <p>Two objectives cover the section. Imitation learning maximizes the likelihood of the logged actions:</p>
                    <BlockMath math="\max_\pi\; \mathbb{E}_{(s,a) \sim D}\big[\log \pi(a \mid s)\big]"/>
                    <Terms items={[
                        ["\\pi", "policy to be learned"],
                        ["D", "dataset, recorded once by a behaviour policy or an expert"],
                        ["(s, a)", "logged state and action"],
                    ]}/>
                    <p>Offline RL maximizes the return, but may only use rewards and transitions found in{" "}
                        <InlineMath math="D"/>. It therefore has to stay near the data:</p>
                    <BlockMath math="\max_\pi\; \mathbb{E}_\pi\Big[\sum_t \gamma^t r_t\Big] \quad \text{subject to } \pi \text{ staying close to } \pi_\beta"/>
                    <Terms items={[
                        ["r_t", "reward at time t"],
                        ["\\gamma", "discount factor"],
                        ["\\pi_\\beta", "behaviour policy that recorded the data"],
                        ["\\pi", "policy to be learned"],
                    ]}/>
                    <p>
                        Both face <strong>distribution shift</strong>. A policy that differs from the one in the data reaches states and
                        considers actions about which the data says nothing. An online agent would find out by trying. Here the
                        error stays, and a value function even prefers the actions it overestimates.
                    </p>
                </>}
                ko={<>
                    <p>이 대분류에는 objective가 둘 나온다. Imitation learning은 기록된 행동의 likelihood를 최대화한다.</p>
                    <BlockMath math="\max_\pi\; \mathbb{E}_{(s,a) \sim D}\big[\log \pi(a \mid s)\big]"/>
                    <Terms items={[
                        ["\\pi", "배우려는 정책"],
                        ["D", "behaviour policy나 expert가 한 번 기록해 둔 데이터"],
                        ["(s, a)", "기록된 상태와 행동"],
                    ]}/>
                    <p>Offline RL은 return을 최대화한다. 다만 <InlineMath math="D"/>에 있는 보상과 transition만 쓸 수 있으므로 데이터 근처에
                        머물러야 한다.</p>
                    <BlockMath math="\max_\pi\; \mathbb{E}_\pi\Big[\sum_t \gamma^t r_t\Big] \quad \text{subject to } \pi \text{ staying close to } \pi_\beta"/>
                    <Terms items={[
                        ["r_t", "시각 t의 보상"],
                        ["\\gamma", "discount factor"],
                        ["\\pi_\\beta", "데이터를 기록한 behaviour policy. 학습한 정책은 이 정책에서 멀어지지 않아야 한다"],
                        ["\\pi", "배우려는 정책"],
                    ]}/>
                    <p>
                        두 경우 모두 <strong>distribution shift</strong>를 겪는다. 데이터를 만든 정책과 다르게 행동하면 데이터에 없는 상태에
                        들어가고, 데이터에 없는 행동을 따져 보게 된다. Online agent라면 해 보고 알아낸다. 여기서는 오차가 그대로 남고, value
                        function은 하필 지나치게 높게 평가한 행동을 고른다.
                    </p>
                </>}
            />

            <h2>{t("Stitching Trajectories", "Trajectory stitching")}</h2>
            <T
                en={<p>
                    The return of the best logged trajectory is not an upper limit. In the figure, one trajectory starts at S and ends
                    badly, and another reaches G from elsewhere. Both pass through the same point. A method that learns values by
                    bootstrapping can join the first half of one to the second half of the other. A method that copies whole
                    trajectories has no reason to do so. The IQL and Decision Transformer pages test this on the same map.
                </p>}
                ko={<p>
                    기록된 trajectory 가운데 가장 좋은 것의 return이 한계는 아니다. 그림에서 한 trajectory는 S에서 출발해 실패로 끝나고, 다른 trajectory는
                    엉뚱한 곳에서 출발해 G에 닿는다. 둘은 같은 지점을 지난다. Bootstrap으로 value를 배우는 방법은 한쪽의 앞부분과 다른 쪽의
                    뒷부분을 이을 수 있다. Trajectory를 통째로 따라 하는 방법에는 그럴 이유가 없다. IQL과 Decision Transformer 페이지에서 같은
                    지도로 이 차이를 시험한다.
                </p>}
            />
            <StitchingFigure labels={{
                first: t("logged trajectory 1", "기록 1"), second: t("logged trajectory 2", "기록 2"),
                joined: t("joined, never logged", "이은 경로, 기록에 없음"), bad: t("fails", "실패"),
            }}/>

            <h2>{t("Comparison of the Methods", "방법 비교")}</h2>
            <T
                en={<>
                    <table>
                        <thead><tr><th>Page</th><th>Needs rewards</th><th>Learns values</th><th>Can stitch</th><th>How it handles missing data</th></tr></thead>
                        <tbody>
                        <tr><td>{link("behavior_cloning", "Behavior cloning")}</td><td>no</td><td>no</td><td>no</td><td>ignores it; DAgger asks the expert for more labels</td></tr>
                        <tr><td>{link("cql", "CQL")}</td><td>yes</td><td>Q</td><td>yes</td><td>lowers the values of actions outside the data</td></tr>
                        <tr><td>{link("iql", "IQL")}</td><td>yes</td><td>Q and V</td><td>yes</td><td>never evaluates such actions</td></tr>
                        <tr><td>{link("decision_transformer", "Decision Transformer")}</td><td>yes, as an input</td><td>no</td><td>no</td><td>imitates, conditioned on a return</td></tr>
                        <tr><td>{link("diffusion_policy", "Diffusion Policy")}</td><td>no</td><td>no</td><td>no</td><td>imitates the full action distribution</td></tr>
                        </tbody>
                    </table>
                    <p>
                        With good demonstrations, imitation is simpler and often sufficient. Offline RL pays off when the data is
                        mixed and has rewards. DAgger is the one method in the table that collects new data while it learns.
                    </p>
                </>}
                ko={<>
                    <table>
                        <thead><tr><th>페이지</th><th>보상이 필요한가</th><th>배우는 value</th><th>stitching</th><th>데이터에 없는 것을 다루는 방법</th></tr></thead>
                        <tbody>
                        <tr><td>{link("behavior_cloning", "Behavior cloning")}</td><td>아니요</td><td>없음</td><td>안 됨</td><td>신경 쓰지 않는다. DAgger는 expert에게 label을 더 받는다</td></tr>
                        <tr><td>{link("cql", "CQL")}</td><td>예</td><td>Q</td><td>됨</td><td>데이터에 없는 행동의 값을 내린다</td></tr>
                        <tr><td>{link("iql", "IQL")}</td><td>예</td><td>Q와 V</td><td>됨</td><td>그런 행동은 평가하지 않는다</td></tr>
                        <tr><td>{link("decision_transformer", "Decision Transformer")}</td><td>예. 입력으로 쓴다</td><td>없음</td><td>안 됨</td><td>Return을 조건으로 따라 한다</td></tr>
                        <tr><td>{link("diffusion_policy", "Diffusion Policy")}</td><td>아니요</td><td>없음</td><td>안 됨</td><td>행동의 분포 전체를 따라 한다</td></tr>
                        </tbody>
                    </table>
                    <p>
                        Demonstration이 좋으면 imitation learning이 더 간단하고 그것으로 충분할 때도 많다. 데이터의 질이 들쭉날쭉하고 보상이 적혀 있으면
                        offline RL을 쓸 만하다. 표에서 학습 도중에 데이터를 새로 모으는 방법은 DAgger뿐이다.
                    </p>
                </>}
            />

            <h2>{t("Notation and Prerequisites", "표기와 배경지식")}</h2>
            <T
                en={<>
                    <p>
                        CQL and IQL build on Q-learning and DQN, in particular on target networks. The other pages need only
                        supervised learning with a neural network. The datasets are generated in code by scripted policies with a
                        fixed seed, so every run can be repeated.
                    </p>
                    <ul>
                        <li><InlineMath math="D"/> is the dataset, <InlineMath math="\pi_\beta"/> the behaviour policy,{" "}
                            <InlineMath math="\pi^*"/> the expert on the behavior cloning page.</li>
                        <li><InlineMath math="\tau"/> is an expectile on the IQL page and a trajectory on the Decision Transformer page, as
                            in the papers.</li>
                        <li>On the Diffusion Policy page an upper index such as <InlineMath math="x^k"/> is a noise level, not a power
                            and not a time step.</li>
                    </ul>
                </>}
                ko={<>
                    <p>
                        CQL과 IQL은 Q-learning과 DQN, 특히 target network를 안다고 가정한다. 나머지 페이지는 신경망으로 하는 supervised learning만 알면
                        된다. 데이터는 스크립트로 짠 정책이 정해진 seed로 만들어 내므로 언제든 똑같이 다시 만들 수 있다.
                    </p>
                    <ul>
                        <li><InlineMath math="D"/>는 데이터, <InlineMath math="\pi_\beta"/>는 behaviour policy다.{" "}
                            <InlineMath math="\pi^*"/>는 behavior cloning 페이지에서 expert를 가리킨다.</li>
                        <li><InlineMath math="\tau"/>는 논문의 표기를 따라 IQL 페이지에서는 expectile, Decision Transformer 페이지에서는
                            trajectory다.</li>
                        <li>Diffusion Policy 페이지에서 <InlineMath math="x^k"/>처럼 위에 붙은 첨자는 noise level이다. 거듭제곱도 시각도
                            아니다.</li>
                    </ul>
                </>}
            />
        </>
    )
}

export default OfflineIntro
