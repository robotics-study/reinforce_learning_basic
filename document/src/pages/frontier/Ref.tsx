// 참고문헌 한 줄. 이 대분류는 문헌이 많아 형식을 한곳에 둔다.
const Ref = ({authors, title, href, venue}: {authors: string; title: string; href: string; venue: string}) => (
    <li>
        {authors}, <a href={href} target="_blank" rel="noopener noreferrer"><em>{title}</em></a>, {venue}.
    </li>
)

export default Ref
