"""RSS sources, city aliases, and Vietnamese news classification keywords."""

RSS_FEEDS = {
    "rss:vnexpress_latest": "https://vnexpress.net/rss/tin-moi-nhat.rss",
    "rss:vnexpress_current_affairs": "https://vnexpress.net/rss/thoi-su.rss",
}

CITY_ALIASES = {
    "Hanoi": (
        "Hà Nội",
        "Ha Noi",
        "Hanoi",
    ),
    "HCMC": (
        "TP.HCM",
        "TP HCM",
        "Thành phố Hồ Chí Minh",
        "Thanh pho Ho Chi Minh",
        "Ho Chi Minh City",
        "HCMC",
        "Sài Gòn",
        "Sai Gon",
    ),
}

CATEGORY_KEYWORDS = {
    "weather_alert": (
        "cảnh báo thời tiết",
        "mưa lớn",
        "mưa dông",
        "dông lốc",
        "bão",
        "áp thấp nhiệt đới",
        "ngập lụt",
        "triều cường",
        "nắng nóng",
        "rét đậm",
        "chất lượng không khí",
        "ô nhiễm không khí",
    ),
    "event": (
        "lễ hội",
        "sự kiện",
        "hội chợ",
        "triển lãm",
        "hòa nhạc",
        "concert",
        "festival",
        "marathon",
        "bắn pháo hoa",
        "khai mạc",
    ),
    "holiday": (
        "nghỉ lễ",
        "ngày nghỉ",
        "Tết Nguyên đán",
        "Tết Dương lịch",
        "Quốc khánh",
        "Giỗ Tổ Hùng Vương",
        "30/4",
        "1/5",
    ),
}
