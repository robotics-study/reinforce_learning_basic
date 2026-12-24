import {lazy, Suspense} from "react";
import {useTr} from "../../libs/i18n";

// 첫 페인트를 막지 않도록 학습 코드는 lazy import로 분리한다.
const HeroTraining = lazy(() => import("./HeroTraining"));

const HeroPanel = () => {
    const t = useTr()
    return (
        <div className="hero-3d">
            <div className="px-4 py-7">
                <Suspense fallback={
                    <div style={{minHeight: 380}}
                         className="flex items-center justify-center text-sm text-muted">
                        {t("loading live demo…", "라이브 데모 로딩 중…")}
                    </div>
                }>
                    <HeroTraining/>
                </Suspense>
            </div>
        </div>
    )
}

export default HeroPanel
