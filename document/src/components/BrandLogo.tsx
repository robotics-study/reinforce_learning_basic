// 행동과 보상이 도는 순환 고리 로고. robotics-study 허브의 브랜드와
// 같은 indigo→cyan 그라디언트를 쓴다. 같은 페이지에 두 개가 동시에 렌더될 수 있어
// 그라디언트 id를 인스턴스마다 달리 받는다.
const BrandLogo = ({size = 26, gradId = "navLogo"}: { size?: number; gradId?: string }) => (
    <svg className="logo" width={size} height={size} viewBox="0 0 24 24" fill="none" aria-hidden="true">
        <defs>
            <linearGradient id={gradId} x1="0" y1="1" x2="1" y2="0">
                <stop stopColor="#6366f1"/>
                <stop offset="1" stopColor="#06b6d4"/>
            </linearGradient>
        </defs>
        <path d="M5 9.5A8 8 0 0 1 19.2 8.6" stroke={`url(#${gradId})`} strokeWidth="1.9" strokeLinecap="round"/>
        <path d="M19 14.5A8 8 0 0 1 4.8 15.4" stroke={`url(#${gradId})`} strokeWidth="1.9" strokeLinecap="round"/>
        <path d="M19.9 4.6L19.4 8.9L15.2 8.3M4.1 19.4L4.6 15.1L8.8 15.7" stroke={`url(#${gradId})`} strokeWidth="1.9"
              strokeLinecap="round" strokeLinejoin="round"/>
        <circle cx="12" cy="12" r="2.6" fill={`url(#${gradId})`}/>
    </svg>
)

export default BrandLogo
