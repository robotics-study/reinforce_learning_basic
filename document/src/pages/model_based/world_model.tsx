import {T, useTr} from "../../libs/i18n";
import {BlockMath, InlineMath} from "../../components/math/Tex";
import Terms from "../../components/math/Terms";
import Proof from "../../components/Proof";
import Pseudocode from "../../components/Pseudocode";
import Source from "../../components/Source";
import TrainingLab from "../../components/lab/TrainingLab";
import {OpenLoopScene} from "../../components/lab/scenes_model_based";
import python from "../../../../python/rl/model_based/world_model.py?raw";
import typescript from "../../libs/rl/algorithms/model_based/world_model.ts?raw";

const RSSM = "\\begin{aligned} h_t &= \\mathrm{GRU}_\\phi(h_{t-1}, z_{t-1}, a_{t-1}) \\\\ z_t &\\sim q_\\phi(z_t \\mid h_t, x_t) &&\\text{(posterior)} \\\\ \\hat z_t &\\sim p_\\phi(\\hat z_t \\mid h_t) &&\\text{(prior)} \\\\ \\hat x_t,\\ \\hat r_t &= \\mathrm{dec}_\\phi(h_t, z_t) \\end{aligned}"
const LOSS = "\\begin{gathered} L(\\phi) = \\mathbb{E}\\sum_t \\Big[ -\\ln p_\\phi(x_t \\mid h_t, z_t) - \\ln p_\\phi(r_t \\mid h_t, z_t) + D_t \\Big] \\\\[4pt] D_t = \\beta_{\\mathrm{dyn}} \\max\\!\\big(f,\\ \\mathrm{KL}(\\mathrm{sg}(q_t) \\,\\Vert\\, p_t)\\big) + \\beta_{\\mathrm{rep}} \\max\\!\\big(f,\\ \\mathrm{KL}(q_t \\,\\Vert\\, \\mathrm{sg}(p_t))\\big) \\end{gathered}"
const LAMBDA = "G_t = \\hat r_{t+1} + \\gamma\\big[(1 - \\lambda)\\, V_\\psi(s_{t+1}) + \\lambda\\, G_{t+1}\\big], \\qquad G_H = V_\\psi(s_H)"
const ACTOR = "\\begin{gathered} L(\\theta) = -\\,\\mathbb{E}\\sum_{t<H} \\Big[ \\mathrm{sg}\\Big(\\frac{G_t - V_\\psi(s_t)}{\\max(1, S)}\\Big) \\ln \\pi_\\theta(a_t \\mid s_t) + \\eta\\, \\mathcal{H}\\big[\\pi_\\theta(\\cdot \\mid s_t)\\big] \\Big] \\\\[4pt] L(\\psi) = \\mathbb{E}\\sum_{t<H} \\big(V_\\psi(s_t) - \\mathrm{sg}(G_t)\\big)^2 \\end{gathered}"
const FACTOR = "p(x_{1:T} \\mid a_{1:T}) = \\int \\prod_{t} p(z_t \\mid h_t)\\, p(x_t \\mid h_t, z_t)\\; dz_{1:T}"
const JENSEN = "\\begin{aligned} \\ln p(x_{1:T} \\mid a_{1:T}) &= \\ln \\mathbb{E}_{q}\\Big[\\prod_t \\frac{p(z_t \\mid h_t)\\, p(x_t \\mid h_t, z_t)}{q(z_t \\mid h_t, x_t)}\\Big] \\\\ &\\ge \\mathbb{E}_{q}\\Big[\\sum_t \\ln p(x_t \\mid h_t, z_t) + \\ln \\frac{p(z_t \\mid h_t)}{q(z_t \\mid h_t, x_t)}\\Big] \\\\ &= \\mathbb{E}_{q} \\sum_t \\Big[\\ln p(x_t \\mid h_t, z_t) - \\mathrm{KL}(q_t \\,\\Vert\\, p_t)\\Big] \\end{aligned}"

const PSEUDOCODE = `D = a few episodes of random actions
for each episode:
    act in the environment:
        h = GRU(h, z, last action);  z ~ posterior(h, image)            # 1
        a ~ policy(h, z);  store image, action, reward in D
    repeat:
        draw short sequences from D
        run the RSSM along them, starting from h = 0                    # 2
        update phi on image, reward and the two KL terms                # 3
        s = the model states (h, z) found on the way, no gradient       # 4
        for H steps:
            a ~ policy(s);  h = GRU(h, z, a);  z ~ prior(h)             # 5
            r = predicted reward
        compute lambda-returns G from the imagined rewards and V        # 6
        update V toward G and the policy with REINFORCE                 # 7`

const WorldModelPage = () => {
    const t = useTr()
    return (
        <>
            <T
                en={<p>
                    A robot with a camera does not observe its state. It receives images, and one image does not even show which way
                    things are moving. A world model learns a compact state from the sequence of images, together with the dynamics of
                    that state. Once this works, the policy can be trained inside the model, on trajectories that never happened. This page
                    builds a small agent of this kind after Dreamer (Hafner et al., 2020, 2025). It learns to catch falling balls from
                    30-pixel images, and its predictions are drawn next to what really happens.
                </p>}
                ko={<p>
                    카메라를 단 로봇은 자기 상태를 직접 볼 수 없다. 받는 것은 이미지뿐이고, 이미지 한 장으로는 물체가 어느 쪽으로 움직이는지도 알
                    수 없다. world model은 이미지의 흐름에서 간결한 상태를 배우고, 그 상태가 어떻게 변하는지도 함께 배운다. 그러면 실제로 일어나지
                    않은 trajectory를 모델 안에서 만들어 정책을 학습할 수 있다. 이 페이지에서는 Dreamer(Hafner et al., 2020, 2025)를 따라 작은 agent를
                    만든다. 픽셀 30개짜리 이미지를 보고 떨어지는 공을 받는 법을 배우며, 모델이 예측한 이미지와 실제 이미지를 나란히 볼 수 있다.
                </p>}
            />

            <h2>{t("The Recurrent State-Space Model", "Recurrent state-space model")}</h2>
            <T
                en={<>
                    <p>
                        The recurrent state-space model (RSSM) comes from PlaNet (Hafner et al., 2019). Its state has two parts. A recurrent
                        network carries a deterministic state <InlineMath math="h"/>, and a random variable <InlineMath math="z"/> holds what
                        cannot be predicted from the past, such as where the next ball appears:
                    </p>
                    <BlockMath math={RSSM}/>
                    <Terms items={[
                        ["x_t, a_t, r_t", "image, action, and reward at step t"],
                        ["h_t", <><strong>new term</strong>: deterministic part of the state, the hidden state of a GRU</>],
                        ["z_t", <><strong>new term</strong>: random part, inferred with the image. Here 4 categorical variables with 6 classes each</>],
                        ["\\hat z_t", "the same variable, predicted without the image"],
                        ["q_\\phi, p_\\phi", "posterior and prior distributions, both networks"],
                        ["\\mathrm{dec}_\\phi, \\hat x_t, \\hat r_t", "decoders and their predictions of image and reward"],
                        ["\\phi", "all weights of the world model"],
                    ]}/>
                    <p>
                        While the agent acts, it uses the posterior, because it sees the images. In imagination there are no images and the
                        prior takes over. The two therefore have to agree, which is the job of the KL term in the loss.
                    </p>
                </>}
                ko={<>
                    <p>
                        recurrent state-space model(RSSM)은 PlaNet(Hafner et al., 2019)에서 나왔다. 상태는 두 부분으로 되어 있다. RNN이
                        deterministic한 상태 <InlineMath math="h"/>를 이어 가고, 확률변수 <InlineMath math="z"/>는 과거로는 예측할 수 없는 것을 담는다.
                        다음 공이 어디에 나타날지가 그런 예다.
                    </p>
                    <BlockMath math={RSSM}/>
                    <Terms items={[
                        ["x_t, a_t, r_t", "스텝 t의 이미지, 행동, 보상"],
                        ["h_t", <><strong>새로 추가된 항</strong>. 상태의 deterministic한 부분. GRU의 hidden state다</>],
                        ["z_t", <><strong>새로 추가된 항</strong>. 이미지를 보고 추정한 stochastic한 부분. 여기서는 값이 6가지인 categorical 변수 4개다</>],
                        ["\\hat z_t", "같은 변수를 이미지 없이 예측한 것"],
                        ["q_\\phi, p_\\phi", "posterior와 prior 분포. 둘 다 신경망이다"],
                        ["\\mathrm{dec}_\\phi, \\hat x_t, \\hat r_t", "decoder와, 그것이 예측한 이미지와 보상"],
                        ["\\phi", "world model의 모든 가중치"],
                    ]}/>
                    <p>
                        실제로 행동할 때는 이미지를 보므로 posterior를 쓴다. latent imagination에서는 이미지가 없으므로 prior를 쓴다. 그래서 두 분포가
                        서로 맞아야 하고, 손실의 KL 항이 이 일을 한다.
                    </p>
                </>}
            />

            <h2>{t("Training the World Model", "World model의 학습")}</h2>
            <T
                en={<>
                    <p>
                        The loss comes from a variational lower bound on the likelihood of the observed images and rewards. DreamerV3 uses this form:
                    </p>
                    <BlockMath math={LOSS}/>
                    <Terms items={[
                        ["\\ln p_\\phi(x_t \\mid h_t, z_t)", "reconstruction of the image. The demo treats each pixel as a coin flip"],
                        ["\\ln p_\\phi(r_t \\mid h_t, z_t)", "prediction of the reward. The demo uses a squared error"],
                        ["q_t, p_t", "posterior and prior at step t"],
                        ["\\mathrm{KL}", "divergence between the two"],
                        ["\\mathrm{sg}", <><strong>new term</strong>: stop-gradient, treats its argument as a constant</>],
                        ["\\beta_{\\mathrm{dyn}}, \\beta_{\\mathrm{rep}}", <><strong>new terms</strong>: weights 1 and 0.1, KL balancing</>],
                        ["f", <><strong>new term</strong>: free nats, a KL below this value gives no gradient</>],
                        ["L(\\phi), \\mathbb{E}", "loss, averaged over stored sequences and posterior samples"],
                    ]}/>
                    <p>
                        Without stop-gradients the KL could be lowered in two ways: a better prior, or a posterior that ignores the image. The
                        second is easy and useless. KL balancing trains the prior ten times as strongly as the posterior. The free nats
                        prevent the model from giving up information just to save the last bit of KL. The samples of{" "}
                        <InlineMath math="z"/> are discrete, and their gradient is passed through as if sampling were the identity
                        (straight-through, from DreamerV2).
                    </p>
                </>}
                ko={<>
                    <p>
                        손실은 관측한 이미지와 보상의 likelihood에 대한 하한(ELBO)에서 나온다. 아래는 DreamerV3에서 쓰는 꼴이다.
                    </p>
                    <BlockMath math={LOSS}/>
                    <Terms items={[
                        ["\\ln p_\\phi(x_t \\mid h_t, z_t)", "이미지 reconstruction. 데모는 픽셀마다 켜질 확률을 예측한다"],
                        ["\\ln p_\\phi(r_t \\mid h_t, z_t)", "보상 예측. 데모는 제곱 오차를 쓴다"],
                        ["q_t, p_t", "스텝 t의 posterior와 prior"],
                        ["\\mathrm{KL}", "두 분포의 차이"],
                        ["\\mathrm{sg}", <><strong>새로 추가된 항</strong>. stop-gradient. 안의 값을 상수로 본다</>],
                        ["\\beta_{\\mathrm{dyn}}, \\beta_{\\mathrm{rep}}", <><strong>새로 추가된 항</strong>. 가중치 1과 0.1. KL balancing이라고 한다</>],
                        ["f", <><strong>새로 추가된 항</strong>. free nats. KL이 이 값보다 작으면 기울기를 주지 않는다</>],
                        ["L(\\phi), \\mathbb{E}", "손실. 저장된 기록과 posterior sample에 대해 평균한다"],
                    ]}/>
                    <p>
                        stop-gradient가 없으면 KL을 줄이는 길이 두 가지다. prior가 더 잘 예측하거나, posterior가 이미지를 무시하면 된다. 뒤쪽은
                        쉽지만 쓸모가 없다. KL balancing은 prior를 posterior보다 열 배 강하게 학습한다. free nats는 모델이 얼마 남지 않은 KL을
                        줄이려고 정보를 버리는 일을 막는다. <InlineMath math="z"/>의 sample은 이산값이라 미분할 수 없다. 그래서 sampling이
                        항등함수인 것처럼 기울기를 그대로 통과시킨다(DreamerV2의 straight-through).
                    </p>
                </>}
            />

            <h2>{t("Learning by Latent Imagination", "Latent imagination으로 학습하기")}</h2>
            <T
                en={<>
                    <p>
                        The policy and the value function read the model state <InlineMath math="s = (h, z)"/>. Starting from states found in
                        real sequences, the model is rolled forward for <InlineMath math="H"/> steps with actions from the policy. The
                        predicted rewards give returns, and the value function covers what lies beyond the horizon:
                    </p>
                    <BlockMath math={LAMBDA}/>
                    <Terms items={[
                        ["G_t", "λ-return of imagined step t"],
                        ["\\hat r_{t+1}", "reward predicted for the next imagined state"],
                        ["s_t", <><strong>new term</strong>: imagined model state, the pair of h and z</>],
                        ["V_\\psi", "value function with weights ψ"],
                        ["\\gamma, \\lambda", "discount and mixing factor, both 0.95 here"],
                        ["H", "imagination horizon"],
                    ]}/>
                    <BlockMath math={ACTOR}/>
                    <Terms items={[
                        ["\\pi_\\theta", "policy with weights θ"],
                        ["G_t, V_\\psi(s_t)", "λ-return and its prediction, the baseline"],
                        ["S", <><strong>new term</strong>: running range of the returns, 95th minus 5th percentile. Large returns are scaled down, small ones are not scaled up</>],
                        ["\\eta, \\mathcal{H}", "entropy coefficient and entropy of the policy"],
                        ["\\mathrm{sg}", "stop-gradient"],
                        ["L(\\theta), L(\\psi)", "losses of the policy and of the value function"],
                        ["\\mathbb{E}", "average over imagined trajectories"],
                    ]}/>
                    <p>
                        This is ordinary actor-critic learning on artificial data. Each real step is used many times, since a new imagined
                        trajectory can start from it at every update. The weakness is the same as for every learned model: the policy optimizes
                        what the model believes. Where the model is wrong, a high imagined return means nothing.
                    </p>
                </>}
                ko={<>
                    <p>
                        정책과 value function은 모델의 상태 <InlineMath math="s = (h, z)"/>를 입력으로 받는다. 실제 기록에서 얻은 상태에서 출발해, 정책이
                        고른 행동으로 모델을 <InlineMath math="H"/>스텝 굴린다. 예측한 보상으로 return을 계산하고, 그 뒤의 몫은 value function으로 채운다.
                    </p>
                    <BlockMath math={LAMBDA}/>
                    <Terms items={[
                        ["G_t", "imagined trajectory의 스텝 t에서의 λ-return"],
                        ["\\hat r_{t+1}", "다음 imagined state에서 예측한 보상"],
                        ["s_t", <><strong>새로 추가된 항</strong>. imagined model state. h와 z를 묶은 것이다</>],
                        ["V_\\psi", "가중치가 ψ인 value function"],
                        ["\\gamma, \\lambda", "discount factor와 혼합 비율. 여기서는 둘 다 0.95다"],
                        ["H", "imagination horizon"],
                    ]}/>
                    <BlockMath math={ACTOR}/>
                    <Terms items={[
                        ["\\pi_\\theta", "가중치가 θ인 정책"],
                        ["G_t, V_\\psi(s_t)", "λ-return과 그 예측값. 예측값이 baseline이다"],
                        ["S", <><strong>새로 추가된 항</strong>. return의 95번째와 5번째 percentile 차이를 이동평균한 값. 큰 return은 줄이고 작은 return은 키우지 않는다</>],
                        ["\\eta, \\mathcal{H}", "entropy coefficient와 정책의 entropy"],
                        ["\\mathrm{sg}", "stop-gradient"],
                        ["L(\\theta), L(\\psi)", "정책과 value function의 손실"],
                        ["\\mathbb{E}", "imagined trajectory에 대한 평균"],
                    ]}/>
                    <p>
                        모델이 만든 데이터를 쓴다는 점만 다르고 학습 방법은 보통의 actor-critic이다. 업데이트할 때마다 실제 스텝에서 새로운 imagined trajectory를 만들 수 있으므로
                        스텝 하나를 여러 번 쓴다. 약점은 학습한 모델이 모두 그렇듯, 정책이 모델이 믿는 것을 최적화한다는 점이다. 모델이 틀린 곳에서는
                        imagined return이 높아도 의미가 없다.
                    </p>
                </>}
            />

            <h2>{t("World Models, PlaNet, and the Dreamer Versions", "World Models, PlaNet, Dreamer의 버전들")}</h2>
            <T
                en={<table>
                    <thead><tr><th>Method</th><th>Latent state</th><th>How it chooses actions</th></tr></thead>
                    <tbody>
                    <tr><td>World Models (2018)</td><td>Image autoencoder and recurrent network, trained one after the other</td>
                        <td>Small linear controller, optimized with an evolution strategy (CMA-ES)</td></tr>
                    <tr><td>PlaNet (2019)</td><td>RSSM with Gaussian z, trained jointly</td><td>CEM planning in latent space, no policy
                        network</td></tr>
                    <tr><td>Dreamer (2020)</td><td>As PlaNet</td><td>Actor-critic in latent imagination, gradients flow back through the
                        dynamics</td></tr>
                    <tr><td>DreamerV2 (2021)</td><td>Categorical z, KL balancing</td><td>Actor-critic, mainly REINFORCE gradients for
                        Atari</td></tr>
                    <tr><td>DreamerV3 (2025)</td><td>Categorical z with 1% uniform mixing, free bits, symlog scaling of inputs</td>
                        <td>REINFORCE with return normalization and a distributional critic, one set of hyperparameters for all
                            domains</td></tr>
                    </tbody>
                </table>}
                ko={<table>
                    <thead><tr><th>방법</th><th>latent state</th><th>행동을 고르는 방법</th></tr></thead>
                    <tbody>
                    <tr><td>World Models (2018)</td><td>이미지 autoencoder와 RNN. 차례로 따로 학습</td>
                        <td>작은 선형 제어기. evolution strategy(CMA-ES)로 최적화</td></tr>
                    <tr><td>PlaNet (2019)</td><td>z가 정규분포인 RSSM. 한꺼번에 학습</td><td>latent space에서 CEM으로 planning. 정책 신경망 없음</td></tr>
                    <tr><td>Dreamer (2020)</td><td>PlaNet과 같음</td><td>latent imagination 위의 actor-critic. 기울기가 dynamics를 거슬러 흐름</td></tr>
                    <tr><td>DreamerV2 (2021)</td><td>categorical z, KL balancing</td><td>actor-critic. Atari에서는 주로 REINFORCE 기울기</td></tr>
                    <tr><td>DreamerV3 (2025)</td><td>균등분포를 1% 섞은 categorical z, free bits, 입력의 symlog 변환</td>
                        <td>return을 정규화한 REINFORCE와 분포형 critic. 모든 영역에서 hyperparameter가 같음</td></tr>
                    </tbody>
                </table>}
            />

            <h2>{t("Properties and Complexity", "성질과 복잡도")}</h2>
            <T
                en={<ul>
                    <li><strong>Works from images and partial observations.</strong> The recurrent state <InlineMath math="h"/> integrates what single
                        images do not show.</li>
                    <li><strong>Cheap to act.</strong> One step of the model and one of the policy per decision, in contrast to planning with
                        CEM or a tree.</li>
                    <li><strong>Expensive to train.</strong> One update costs a pass through <InlineMath math="B \cdot T"/> real steps and{" "}
                        <InlineMath math="N \cdot H"/> imagined ones, for <InlineMath math="B"/> sequences of length{" "}
                        <InlineMath math="T"/> and <InlineMath math="N"/> imagined starts.</li>
                    <li><strong>The model spends capacity on pixels.</strong> The reconstruction loss counts every pixel equally, so a tiny
                        object that decides the reward can be missed while the background is modelled perfectly.</li>
                    <li><strong>No convergence guarantee</strong> for the combination of learned model, learned value, and policy gradient.</li>
                </ul>}
                ko={<ul>
                    <li><strong>이미지와 부분 관측에서도 된다.</strong> 이미지 한 장에 없는 정보를 recurrent state <InlineMath math="h"/>가 모은다.</li>
                    <li><strong>행동할 때 계산이 적다.</strong> 결정마다 모델 한 스텝과 정책 한 번이면 된다. CEM이나 tree search로 planning하는 방법보다 훨씬
                        싸다.</li>
                    <li><strong>학습은 비싸다.</strong> 길이 <InlineMath math="T"/>인 기록 <InlineMath math="B"/>개와 imagined trajectory의 출발점{" "}
                        <InlineMath math="N"/>개를 쓰면, 업데이트 한 번에 실제 스텝 <InlineMath math="B \cdot T"/>개와 imagined step{" "}
                        <InlineMath math="N \cdot H"/>개를 계산한다.</li>
                    <li><strong>픽셀을 맞히는 데 용량을 쓴다.</strong> reconstruction loss는 모든 픽셀을 똑같이 센다. 배경은 완벽하게 그리면서 보상을 좌우하는
                        작은 물체를 놓칠 수 있다.</li>
                    <li><strong>수렴 보장이 없다.</strong> 학습한 모델, 학습한 value, policy gradient를 함께 쓰기 때문이다.</li>
                </ul>}
            />

            <h2>{t("The Algorithm", "알고리즘")}</h2>
            <T
                en={<p>After every real episode the world model and the actor-critic are updated several times.</p>}
                ko={<p>실제 episode가 끝날 때마다 world model과 actor-critic을 여러 번 업데이트한다.</p>}
            />
            <Pseudocode code={PSEUDOCODE}/>
            <T
                en={<ol>
                    <li>Keep the model state running while acting. Resetting it inside an episode would erase the history held in the recurrent state.</li>
                    <li>Sequences are cut from the middle of episodes and start with a recurrent state of zero. The first steps of each window are
                        therefore poorly informed.</li>
                    <li>Update the world model. The policy and the value function do not send gradients into it.</li>
                    <li>Use every state of the batch as a possible start, so that imagination covers all phases of the task.</li>
                    <li>Roll forward with the prior. Using the posterior here is a mistake, since it would need images that do not exist.</li>
                    <li>Compute the returns backwards from the last imagined state.</li>
                    <li>Update the value function and the policy. Both treat the return as a constant.</li>
                </ol>}
                ko={<ol>
                    <li>행동하는 동안 모델의 상태를 계속 이어 간다. episode 중간에 초기화하면 recurrent state에 쌓인 정보가 사라진다.</li>
                    <li>기록은 episode 중간에서 잘라 오고 0인 recurrent state로 시작한다. 그래서 창마다 처음 몇 스텝은 정보가 모자란다.</li>
                    <li>world model을 업데이트한다. 정책과 value function의 기울기는 이쪽으로 흘려보내지 않는다.</li>
                    <li>batch에 나온 모든 상태를 출발점 후보로 쓴다. 그래야 imagined trajectory가 과제의 여러 국면을 고루 포함한다.</li>
                    <li>prior로 굴린다. 여기에 posterior를 쓰는 것은 실수다. 있지도 않은 이미지가 필요해진다.</li>
                    <li>마지막 imagined state에서 거꾸로 return을 계산한다.</li>
                    <li>value function과 정책을 업데이트한다. 둘 다 return을 상수로 본다.</li>
                </ol>}
            />

            <Proof title={t("The lower bound on the log-likelihood behind the loss", "손실의 근거가 되는 log-likelihood의 하한 (ELBO)")}>
                <T
                    en={<>
                        <p>
                            <strong>Assumptions.</strong> The model generates the images step by step: <InlineMath math="h_t"/> is a function
                            of the earlier <InlineMath math="z"/> and actions, <InlineMath math="z_t"/> is drawn from the prior, and{" "}
                            <InlineMath math="x_t"/> depends on <InlineMath math="(h_t, z_t)"/>. The posterior is positive wherever the prior
                            is. Rewards are left out, since they enter exactly like the images. For categorical <InlineMath math="z"/> read
                            the integral as a sum.
                        </p>
                        <p><strong>Step 1.</strong> The likelihood of the images given the actions is</p>
                        <BlockMath math={FACTOR}/>
                        <Terms items={[
                            ["x_{1:T}, a_{1:T}", "all images and actions of a sequence of length T"],
                            ["p(z_t \\mid h_t)", "prior"],
                            ["p(x_t \\mid h_t, z_t)", "image decoder"],
                            ["z_{1:T}", "all random parts of the state, integrated out"],
                        ]}/>
                        <p>
                            <strong>Step 2.</strong> Multiply and divide by the posterior, which turns the integral into an expectation, and
                            apply Jensen's inequality to the concave logarithm:
                        </p>
                        <BlockMath math={JENSEN}/>
                        <Terms items={[
                            ["\\mathbb{E}_q", "average over states drawn step by step from the posterior"],
                            ["q(z_t \\mid h_t, x_t)", "posterior"],
                            ["p(z_t \\mid h_t), p(x_t \\mid h_t, z_t)", "prior and image decoder"],
                            ["q_t, p_t", "short for posterior and prior at step t"],
                            ["\\mathrm{KL}(q_t \\Vert p_t)", "expected log ratio of posterior and prior"],
                        ]}/>
                        <p>
                            The negative of the last line is the loss with <InlineMath math="f = 0"/> and a total KL weight of 1. The values
                            used in practice (free nats, separate weights that sum to 1.1) change the gradient on purpose, so the trained loss
                            is no longer exactly this bound. <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                    ko={<>
                        <p>
                            <strong>가정.</strong> 모델은 이미지를 한 스텝씩 만들어 낸다. <InlineMath math="h_t"/>는 앞선{" "}
                            <InlineMath math="z"/>와 행동의 함수이고, <InlineMath math="z_t"/>는 prior에서 뽑으며, <InlineMath math="x_t"/>는{" "}
                            <InlineMath math="(h_t, z_t)"/>에 따라 정해진다. prior가 양수인 곳에서는 posterior도 양수다. 보상은 이미지와 똑같이
                            들어가므로 생략한다. <InlineMath math="z"/>가 categorical이면 적분을 합으로 읽는다.
                        </p>
                        <p><strong>1단계.</strong> 행동이 주어졌을 때 이미지의 likelihood는 다음과 같다.</p>
                        <BlockMath math={FACTOR}/>
                        <Terms items={[
                            ["x_{1:T}, a_{1:T}", "길이 T인 기록의 모든 이미지와 행동"],
                            ["p(z_t \\mid h_t)", "prior"],
                            ["p(x_t \\mid h_t, z_t)", "이미지 decoder"],
                            ["z_{1:T}", "상태의 stochastic한 부분 전체. 적분해서 없앤다"],
                        ]}/>
                        <p>
                            <strong>2단계.</strong> posterior를 곱하고 나누면 적분이 기댓값이 된다. log가 concave이므로 Jensen 부등식을 쓴다.
                        </p>
                        <BlockMath math={JENSEN}/>
                        <Terms items={[
                            ["\\mathbb{E}_q", "posterior에서 한 스텝씩 뽑은 상태에 대한 평균"],
                            ["q(z_t \\mid h_t, x_t)", "posterior"],
                            ["p(z_t \\mid h_t), p(x_t \\mid h_t, z_t)", "prior와 이미지 decoder"],
                            ["q_t, p_t", "스텝 t의 posterior와 prior를 줄여 쓴 것"],
                            ["\\mathrm{KL}(q_t \\Vert p_t)", "posterior와 prior의 로그 비율의 기댓값"],
                        ]}/>
                        <p>
                            마지막 줄의 부호를 바꾸면 <InlineMath math="f = 0"/>이고 KL 가중치의 합이 1일 때의 손실이 된다. 실제로 쓰는 값(free
                            nats, 합이 1.1인 두 가중치)은 기울기를 일부러 바꾼 것이다. 그래서 학습에 쓰는 손실은 이 하한과 정확히 같지는 않다.{" "}
                            <InlineMath math="\blacksquare"/>
                        </p>
                    </>}
                />
            </Proof>

            <h2>Demo</h2>
            <T
                en={<>
                    <p>
                        Five balls fall one after another. Each drifts sideways, bounces off the walls, and gives +1 if the paddle is under it
                        when it lands and −1 otherwise. The left image is the real game. The right one is the model's open-loop prediction: the model receives the first two images, then continues with the prior alone, given only the actions. Watch the first ball. The later
                        balls appear at random columns, which no model can know, so there the prediction may show a different ball or a blur. The full run takes two to three minutes. Improvement
                        shows after about 100 episodes.
                    </p>
                    <ul>
                        <li>The prediction error falls first and the share of caught balls follows. In eight runs with the default settings
                            the share rose from about 0.2 to above 0.9 at the end.</li>
                        <li><code>recurrent = off</code> removes the recurrent state. One image does not show the direction of the ball. The prediction error stays high, and even after 400 episodes the agent caught fewer than 0.4 of the balls.</li>
                        <li><code>stochastic = off</code> replaces the random <InlineMath math="z"/> by a deterministic one. The first ball is
                            predicted well, but the agent learned more slowly and ended between 0.6 and 0.75.</li>
                        <li><code>horizon = 3</code> often works as well. A ball falls for only a few steps, and the value function covers the
                            rest. One of our three runs stopped near 0.75.</li>
                        <li><code>train_steps = 2</code> trains less per episode and needs many more episodes.</li>
                    </ul>
                    <p>
                        Simplifications compared with DreamerV3: small fully connected networks instead of convolutions, no predictor for the end
                        of an episode because this task never ends early, squared errors for reward and value instead of a two-hot distribution, no slowly
                        updated copy of the critic, a recurrent state that starts at zero for each training window, and 0.1 free nats instead of 1.
                    </p>
                </>}
                ko={<>
                    <p>
                        공 다섯 개가 차례로 떨어진다. 공은 옆으로 흐르고 벽에 튕긴다. 땅에 닿을 때 아래에 paddle이 있으면 +1, 없으면 −1을 받는다. 왼쪽이
                        실제 게임이고 오른쪽이 모델의 open-loop prediction이다. 모델은 처음 이미지 두 장만 보고, 그 뒤로는 행동만 받아 prior로 이어 간다. 비교할 때는 첫 번째 공을
                        보면 된다. 다음 공들은 무작위 열에서 나타나 어떤 모델도 미리 알 수 없다. 그래서 prediction에는 다른 공이나 흐릿한 자국이 보일 수 있다.
                        끝까지 돌리면 2~3분이 걸리고, 100 episode쯤이면 나아지는 것이 보인다.
                    </p>
                    <ul>
                        <li>prediction error가 먼저 줄고 받아 낸 공의 비율이 뒤따라 오른다. 기본 설정으로 여덟 번 돌렸더니 처음에 0.2 정도이던 비율이
                            끝에는 모두 0.9를 넘었다.</li>
                        <li><code>recurrent = off</code>는 recurrent state를 없앤다. 이미지 한 장으로는 공의 방향을 알 수 없다. prediction error가 계속 크고, 400
                            episode 뒤에도 받은 비율이 0.4를 넘지 못했다.</li>
                        <li><code>stochastic = off</code>는 stochastic한 <InlineMath math="z"/>를 deterministic한 값으로 바꾼다. 첫 번째 공은 잘 예측하지만
                            더 느리게 배워서 0.6에서 0.75 사이에 그쳤다.</li>
                        <li><code>horizon = 3</code>도 대체로 잘 된다. 공이 떨어지는 시간이 몇 스텝뿐이고 나머지는 value function이
                            채운다. 다만 세 번 가운데 한 번은 0.75 근처에서 멈췄다.</li>
                        <li><code>train_steps = 2</code>는 episode마다 학습을 덜 해서 훨씬 많은 episode가 필요하다.</li>
                    </ul>
                    <p>
                        DreamerV3보다 단순하게 만든 부분은 다음과 같다. convolution 대신 작은 fully connected network를 쓴다. 이 과제는 도중에 끝나지 않으므로
                        episode의 끝을 예측하지 않는다. 보상과 value에는 two-hot 분포 대신 제곱 오차를 쓴다. critic의 느린 복사본이 없다. 학습용 창은
                        언제나 0인 recurrent state에서 시작한다. free nats는 1이 아닌 0.1이다.
                    </p>
                </>}
            />
            <TrainingLab
                slug="world_model"
                label={t("A small Dreamer that catches balls", "공을 받는 작은 Dreamer")}
                xLabel={{en: "episode", ko: "episode"}}
                controls={[
                    {name: "recurrent", values: [true, false]},
                    {name: "stochastic", values: [true, false]},
                    {name: "horizon", values: [3, 8]},
                    {name: "train_steps", values: [2, 8]},
                ]}
                charts={[
                    {
                        title: {en: "Share of balls caught", ko: "받아 낸 공의 비율"}, smooth: 15, yRange: [0, 1],
                        series: [{metric: "caught", label: {en: "caught", ko: "받은 비율"}}],
                    },
                    {
                        title: {en: "Open-loop prediction error on the first ball", ko: "첫 번째 공에 대한 open-loop prediction error"}, smooth: 15,
                        series: [{metric: "open_loop_error", label: {en: "sum of absolute pixel errors", ko: "픽셀 절대 오차의 합"}}],
                    },
                ]}
                scene={({frame}) => <OpenLoopScene arrays={frame.arrays}/>}
            />

            <h2>Implementation</h2>
            <Source section="model_based" slug="world_model" python={python} typescript={typescript}/>

            <h2>References</h2>
            <ul>
                <li>
                    D. Ha, J. Schmidhuber,{" "}
                    <a href="https://arxiv.org/abs/1803.10122" target="_blank" rel="noopener noreferrer"><em>World Models</em></a>, 2018.
                </li>
                <li>
                    D. Hafner et al.,{" "}
                    <a href="https://arxiv.org/abs/1811.04551" target="_blank" rel="noopener noreferrer">
                        <em>Learning Latent Dynamics for Planning from Pixels</em></a>, ICML 2019 (PlaNet).
                </li>
                <li>
                    D. Hafner, T. Lillicrap, J. Ba, M. Norouzi,{" "}
                    <a href="https://arxiv.org/abs/1912.01603" target="_blank" rel="noopener noreferrer">
                        <em>Dream to Control: Learning Behaviors by Latent Imagination</em></a>, ICLR 2020 (Dreamer).
                </li>
                <li>
                    D. Hafner, T. Lillicrap, M. Norouzi, J. Ba,{" "}
                    <a href="https://arxiv.org/abs/2010.02193" target="_blank" rel="noopener noreferrer">
                        <em>Mastering Atari with Discrete World Models</em></a>, ICLR 2021 (DreamerV2).
                </li>
                <li>
                    D. Hafner, J. Pasukonis, J. Ba, T. Lillicrap,{" "}
                    <a href="https://doi.org/10.1038/s41586-025-08744-2" target="_blank" rel="noopener noreferrer">
                        <em>Mastering diverse control tasks through world models</em></a>, Nature 640, 2025 (DreamerV3).
                </li>
            </ul>
        </>
    )
}

export default WorldModelPage
