import CodeTabs from "./CodeTabs"
import {AlgoSection} from "../../types/global"

const REPO = "https://github.com/robotics-study/reinforce_learning_basic/blob/main"

interface SourceProps {
    section: AlgoSection
    slug: string
    python: string         // ?raw로 가져온 소스
    typescript: string
}

// Implementation 절의 소스 패널. 저장소의 실제 파일을 보여 주고 GitHub 링크를 단다.
const Source = ({section, slug, python, typescript}: SourceProps) => {
    const file = (path: string, code: string) => ({name: path, code, href: `${REPO}/${path}`})
    return (
        <CodeTabs tabs={[
            {label: "python", lang: "python", files: [file(`python/rl/${section}/${slug}.py`, python)]},
            {
                label: "typescript", lang: "typescript",
                files: [file(`document/src/libs/rl/algorithms/${section}/${slug}.ts`, typescript)],
            },
        ]}/>
    )
}

export default Source
