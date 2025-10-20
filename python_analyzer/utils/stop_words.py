EN_STOP_WORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any", "are", "aren't", "as", "at", 
    "be", "because", "been", "before", "being", "below", "between", "both", "but", "by", 
    "can't", "cannot", "could", "couldn't", "did", "didn't", "do", "does", "doesn't", "doing", "don't", "down", "during", 
    "each", 
    "few", "for", "from", "further", 
    "had", "hadn't", "has", "hasn't", "have", "haven't", "having", "he", "he'd", "he'll", "he's", "her", "here", "here's", "hers", "herself", "him", "himself", "his", "how", "how's", 
    "i", "i'd", "i'll", "i'm", "i've", "if", "in", "into", "is", "isn't", "it", "it's", "its", "itself", 
    "let's", 
    "me", "more", "most", "mustn't", "my", "myself", 
    "no", "nor", "not", 
    "of", "off", "on", "once", "only", "or", "other", "ought", "our", "ours", "ourselves", "out", "over", "own", 
    "same", "shan't", "she", "she'd", "she'll", "she's", "should", "shouldn't", "so", "some", "such", 
    "than", "that", "that's", "the", "their", "theirs", "them", "themselves", "then", "there", "there's", "these", "they", "they'd", "they'll", "they're", "they've", "this", "those", "through", "to", "too", 
    "under", "until", "up", 
    "very", 
    "was", "wasn't", "we", "we'd", "we'll", "we're", "we've", "were", "weren't", "what", "what's", "when", "when's", "where", "where's", "which", "while", "who", "who's", "whom", "why", "why's", "with", "won't", "would", "wouldn't", 
    "you", "you'd", "you'll", "you're", "you've", "your", "yours", "yourself", "yourselves"
}

KO_STOP_WORDS = {
    # General
    "작업", "수행", "처리", "관련", "기반", "적용", "항목", "내용", "문제", "경우", "부분", "사항", "기존", "과정", "이후",
    "이유", "사용", "통해", "위해", "해당", "현재", "필요", "존재", "상태", "진행", "판단", "목적", "규칙", "설정", "결과",
    "기능", "추가", "삭제", "변경", "수정", "확인", "검토", "공유", "요청", "전달", "보고", "시작", "종료", "생성", "제거",

    # Time
    "오늘", "어제", "내일", "오전", "오후", "시간", "일자", "기간",

    # People & Roles
    "사용자", "담당자", "우리", "저희", "팀",

    # Places & Things
    "시스템", "데이터", "파일", "코드", "로직", "화면", "서버", "환경", "문서", "이슈", "버그", "테스트", "프로젝트", "일정",
    "회의", "업무", "방식", "방법", "형태", "리스트", "목록",

    # Verbs & Adjectives
    "있다", "없다", "하다", "되다", "가능", "불가능", "입니다", "습니다", "합니다", "됩니다", "발생", "조치", "예정",

    # Conjunctions & Adverbs
    "그리고", "그러나", "그래서", "또는", "및", "등", "와", "과", "만약", "때문", "대한", "대해", "매우", "아주", "너무",
    "그냥",

    # Pronouns & Determiners
    "이것", "그것", "저것", "여기", "거기", "저기", "모든", "각각", "일부",

    # Development
    "개선", "개발", "리팩토링", "분석", "설계", "배포", "로컬", "운영", "빌드", "커밋",
}
