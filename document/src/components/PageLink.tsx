import {ReactNode} from "react";
import {useAlgoNav} from "../libs/nav";

// 본문에서 다른 페이지로 가는 링크. 읽던 언어를 유지한다.
const PageLink = ({slug, children}: {slug: string; children: ReactNode}) => {
    const {toPage} = useAlgoNav()
    return <a {...toPage(slug)}>{children}</a>
}

export default PageLink
