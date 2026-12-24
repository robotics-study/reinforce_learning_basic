import {ComponentType} from "react";

// 영/한 두 언어 문자열 쌍. 언어에 따라 바뀌는 메타데이터에 쓴다.
export interface Localized<T = string> {
    en: T,
    ko: T,
}

// 대분류. 소스 트리(python/rl/<section>), configs, 브라우저 엔진 디렉토리와 1:1이다.
export type AlgoSection = "foundations" | "tabular" | "value_based" | "policy_gradient"
    | "continuous" | "model_based" | "offline" | "frontier" | "robotics";

export interface IAlgoData {
    // URL 경로(/algo/<slug>)이자 config와 소스 파일의 이름.
    slug: string,
    title: Localized,
    section: AlgoSection,
    // 홈 카드와 검색 결과에 쓰는 한두 문장.
    blurb?: Localized,
    // React.lazy로 불러오는 본문. 없으면 아직 쓰지 않은 페이지다.
    contents?: ComponentType,
    // 본문 h2 제목 목록. 렌더된 제목과 글자까지 같아야 목차와 검색의 앵커가 맞는다.
    sections?: Localized[],
}

export interface ISection {
    id: AlgoSection,
    title: Localized,
    desc: Localized,
    // 대분류 소개 페이지의 본문과 h2 제목들.
    contents?: ComponentType,
    sections: Localized[],
    // 학습 순서대로 놓은 알고리즘.
    algorithms: IAlgoData[],
}
