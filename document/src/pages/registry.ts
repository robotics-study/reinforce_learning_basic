import {IAlgoData, ISection} from "../../types/global";
import foundations from "./foundations";
import tabular from "./tabular";
import value_based from "./value_based";
import policy_gradient from "./policy_gradient";
import continuous from "./continuous";
import model_based from "./model_based";
import offline from "./offline";
import frontier from "./frontier";
import robotics from "./robotics";

// 사이트의 목차. 배열 순서가 홈, 사이드바, 이전/다음 링크의 학습 순서다. 페이지 정보는
// 대분류마다 pages/<section>/index.ts에 둔다.
export const SECTIONS: ISection[] = [
    foundations,
    tabular,
    value_based,
    policy_gradient,
    continuous,
    model_based,
    offline,
    frontier,
    robotics,
]

export const ALGORITHMS: IAlgoData[] = SECTIONS.flatMap((s) => s.algorithms)

export const sectionOf = (algo: IAlgoData): ISection => SECTIONS.find((s) => s.id === algo.section)!
