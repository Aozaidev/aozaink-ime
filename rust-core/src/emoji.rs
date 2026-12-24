use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;

use crate::dict::Candidate;

static GLOBAL_EMOJI_CANDIDATES: AtomicBool = AtomicBool::new(true);

pub fn set_global_emoji_candidates_enabled(enabled: bool) {
    GLOBAL_EMOJI_CANDIDATES.store(enabled, Ordering::Relaxed);
}

pub fn global_emoji_candidates_enabled() -> bool {
    GLOBAL_EMOJI_CANDIDATES.load(Ordering::Relaxed)
}

/// Curated whole-word Chinese -> single representative Unicode Emoji mapping.
///
/// Rules:
/// - Whole-word exact lookup only (never split multi-char words into chars).
/// - Avoid ultra-common grammatical particles or vague single chars (`好/行/对/错/话/妈/爸`).
/// - All emojis are API 26+ universally rendered standard Unicode emojis.
const EMOJI_PAIRS: &[(&str, &str)] = &[
    // --- Zodiac & Animals ---
    ("马", "🐎"),
    ("小马", "🐴"),
    ("大马", "🐎"),
    ("骏马", "🐎"),
    ("白马", "🐎"),
    ("黑马", "🐎"),
    ("斑马", "🦓"),
    ("独角兽", "🦄"),
    ("鼠", "🐀"),
    ("老鼠", "🐭"),
    ("仓鼠", "🐹"),
    ("松鼠", "🐿️"),
    ("牛", "🐮"),
    ("奶牛", "🐄"),
    ("水牛", "🐃"),
    ("公牛", "🐂"),
    ("虎", "🐯"),
    ("老虎", "🐯"),
    ("兔", "🐰"),
    ("兔子", "🐰"),
    ("小兔", "🐰"),
    ("龙", "🐉"),
    ("恐龙", "🦕"),
    ("霸王龙", "🦖"),
    ("蛇", "🐍"),
    ("羊", "🐑"),
    ("绵羊", "🐑"),
    ("山羊", "🐐"),
    ("小羊", "🐑"),
    ("猴", "🐒"),
    ("猴子", "🐒"),
    ("猩猩", "🦍"),
    ("鸡", "🐔"),
    ("公鸡", "🐓"),
    ("母鸡", "🐔"),
    ("小鸡", "🐥"),
    ("狗", "🐶"),
    ("小狗", "🐶"),
    ("狗狗", "🐶"),
    ("柴犬", "🐕"),
    ("猪", "🐷"),
    ("小猪", "🐷"),
    ("猪猪", "🐷"),
    ("野猪", "🐗"),
    ("猫", "🐱"),
    ("小猫", "🐱"),
    ("猫咪", "🐱"),
    ("猫猫", "🐱"),
    ("熊猫", "🐼"),
    ("大熊猫", "🐼"),
    ("熊", "🐻"),
    ("北极熊", "🐻"),
    ("考拉", "🐨"),
    ("狐狸", "🦊"),
    ("狼", "🐺"),
    ("狮子", "🦁"),
    ("大象", "🐘"),
    ("长颈鹿", "🦒"),
    ("河马", "🦛"),
    ("犀牛", "🦏"),
    ("骆驼", "🐫"),
    ("鹿", "🦌"),
    ("梅花鹿", "🦌"),
    ("鱼", "🐟"),
    ("小鱼", "🐟"),
    ("金鱼", "🐠"),
    ("热带鱼", "🐠"),
    ("鲨鱼", "🦈"),
    ("鲸鱼", "🐳"),
    ("海豚", "🐬"),
    ("章鱼", "🐙"),
    ("乌贼", "🦑"),
    ("虾", "🦐"),
    ("大虾", "🦐"),
    ("龙虾", "🦞"),
    ("蟹", "🦀"),
    ("螃蟹", "🦀"),
    ("大闸蟹", "🦀"),
    ("海龟", "🐢"),
    ("乌龟", "🐢"),
    ("龟", "🐢"),
    ("蛙", "🐸"),
    ("青蛙", "🐸"),
    ("鳄鱼", "🐊"),
    ("蜥蜴", "🦎"),
    ("鸟", "🐦"),
    ("小鸟", "🐦"),
    ("鸽子", "🕊️"),
    ("老鹰", "🦅"),
    ("猫头鹰", "🦉"),
    ("鸭", "🦆"),
    ("鸭子", "🦆"),
    ("小鸭子", "🦆"),
    ("鹅", "🦢"),
    ("天鹅", "🦢"),
    ("大鹅", "🦢"),
    ("企鹅", "🐧"),
    ("孔雀", "🦚"),
    ("鹦鹉", "🦜"),
    ("火烈鸟", "🦩"),
    ("蝙蝠", "🦇"),
    ("刺猬", "🦔"),
    ("蝴蝶", "🦋"),
    ("蜜蜂", "🐝"),
    ("瓢虫", "🐞"),
    ("蚂蚁", "🐜"),
    ("蜘蛛", "🕷️"),
    ("蜗牛", "🐌"),
    ("毛毛虫", "🐛"),
    ("蝎子", "🦂"),
    ("蚊子", "🦟"),
    ("蜻蜓", "🦋"),
    ("贝壳", "🐚"),
    ("爪子", "🐾"),
    ("脚印", "🐾"),
    // --- Smileys, Emotions & Chat ---
    ("笑", "😄"),
    ("大笑", "😂"),
    ("哈哈", "😂"),
    ("哈哈哈", "🤣"),
    ("笑哭", "😂"),
    ("笑死", "🤣"),
    ("微笑", "🙂"),
    ("傻笑", "😄"),
    ("苦笑", "😅"),
    ("偷笑", "🤭"),
    ("坏笑", "😏"),
    ("憨笑", "😁"),
    ("呲牙", "😁"),
    ("开心", "😄"),
    ("高兴", "😊"),
    ("快乐", "😊"),
    ("愉快", "😊"),
    ("兴奋", "🤩"),
    ("激动", "🤩"),
    ("期待", "🤩"),
    ("幸福", "🥰"),
    ("甜蜜", "🥰"),
    ("可爱", "🥰"),
    ("害羞", "😳"),
    ("脸红", "😳"),
    ("爱你", "❤️"),
    ("我爱你", "❤️"),
    ("喜欢", "🥰"),
    ("喜爱", "❤️"),
    ("心动", "💓"),
    ("爱", "❤️"),
    ("爱心", "❤️"),
    ("红心", "❤️"),
    ("心", "❤️"),
    ("心碎", "💔"),
    ("失恋", "💔"),
    ("亲亲", "😘"),
    ("么么哒", "😘"),
    ("飞吻", "😘"),
    ("拥抱", "🤗"),
    ("抱抱", "🤗"),
    ("撒娇", "🥺"),
    ("委屈", "🥺"),
    ("可怜", "🥺"),
    ("求求", "🥺"),
    ("哭", "😭"),
    ("大哭", "😭"),
    ("哭泣", "😭"),
    ("流泪", "😢"),
    ("落泪", "😢"),
    ("伤心", "😢"),
    ("难过", "😢"),
    ("失望", "😞"),
    ("沮丧", "😔"),
    ("郁闷", "😔"),
    ("焦虑", "😰"),
    ("紧张", "😰"),
    ("担心", "😟"),
    ("害怕", "😨"),
    ("恐惧", "😱"),
    ("吓死", "😱"),
    ("吓一跳", "😱"),
    ("震惊", "😱"),
    ("惊讶", "😮"),
    ("惊呆", "😲"),
    ("生气", "😠"),
    ("发火", "😡"),
    ("愤怒", "😡"),
    ("火大", "😡"),
    ("怒", "😡"),
    ("暴怒", "🤬"),
    ("抓狂", "😫"),
    ("崩溃", "😫"),
    ("无奈", "😑"),
    ("无语", "😑"),
    ("沉默", "😶"),
    ("冷漠", "😐"),
    ("翻白眼", "🙄"),
    ("白眼", "🙄"),
    ("鄙视", "😒"),
    ("嫌弃", "😒"),
    ("汗", "😅"),
    ("流汗", "😅"),
    ("尴尬", "😅"),
    ("社死", "😅"),
    ("得意", "😎"),
    ("帅气", "😎"),
    ("酷", "😎"),
    ("墨镜", "😎"),
    ("装酷", "😎"),
    ("思考", "🤔"),
    ("疑惑", "🤔"),
    ("疑问", "🤔"),
    ("奇怪", "🤨"),
    ("好奇", "🧐"),
    ("调皮", "😜"),
    ("吐舌", "😛"),
    ("鬼脸", "🤪"),
    ("眨眼", "😉"),
    ("发呆", "😵"),
    ("晕", "😵"),
    ("头晕", "😵"),
    ("困", "😴"),
    ("好困", "😴"),
    ("犯困", "🥱"),
    ("打哈欠", "🥱"),
    ("睡觉", "😴"),
    ("睡了", "😴"),
    ("生病", "🤒"),
    ("发烧", "🤒"),
    ("感冒", "🤧"),
    ("打喷嚏", "🤧"),
    ("头疼", "🤕"),
    ("受伤", "🤕"),
    ("呕吐", "🤮"),
    ("恶心", "🤢"),
    ("吐", "🤮"),
    ("闭嘴", "🤐"),
    ("保密", "🤫"),
    ("嘘", "🤫"),
    ("小声", "🤫"),
    ("流口水", "🤤"),
    ("馋", "🤤"),
    ("好吃", "😋"),
    ("美味", "😋"),
    ("美味佳肴", "😋"),
    ("财迷", "🤑"),
    ("吃瓜", "🍉"),
    ("天使", "😇"),
    ("恶魔", "😈"),
    ("小丑", "🤡"),
    ("幽灵", "👻"),
    ("骷髅", "💀"),
    ("外星人", "👽"),
    ("机器人", "🤖"),
    ("大便", "💩"),
    ("屎", "💩"),
    ("梦", "💭"),
    ("做梦", "💭"),
    ("晚安", "🌙"),
    ("早安", "☀️"),
    ("早上好", "☀️"),
    ("中午好", "🌤️"),
    ("下午好", "🌤️"),
    ("晚上好", "🌙"),
    // --- Gestures, People & Social ---
    ("妈妈", "👩"),
    ("爸爸", "👨"),
    ("爷爷", "👴"),
    ("奶奶", "👵"),
    ("宝宝", "👶"),
    ("婴儿", "👶"),
    ("女孩", "👧"),
    ("男孩", "👦"),
    ("朋友", "🤝"),
    ("握手", "🤝"),
    ("加油", "💪"),
    ("努力", "💪"),
    ("健身", "🏋️"),
    ("肌肉", "💪"),
    ("健康", "💪"),
    ("身体健康", "💪"),
    ("强壮", "💪"),
    ("厉害", "👍"),
    ("太棒了", "👍"),
    ("棒", "👍"),
    ("赞", "👍"),
    ("点赞", "👍"),
    ("真棒", "👍"),
    ("牛逼", "👍"),
    ("踩", "👎"),
    ("差评", "👎"),
    ("好的", "👌"),
    ("可以", "👌"),
    ("没问题", "👌"),
    ("妥妥", "👌"),
    ("搞定", "👌"),
    ("鼓掌", "👏"),
    ("拍手", "👏"),
    ("掌声", "👏"),
    ("祈祷", "🙏"),
    ("拜托", "🙏"),
    ("谢谢", "🙏"),
    ("感谢", "🙏"),
    ("多谢", "🙏"),
    ("辛苦了", "🙏"),
    ("合十", "🙏"),
    ("对不起", "🙇"),
    ("抱歉", "🙇"),
    ("鞠躬", "🙇"),
    ("你好", "👋"),
    ("您好", "👋"),
    ("哈喽", "👋"),
    ("再见", "👋"),
    ("拜拜", "👋"),
    ("挥手", "👋"),
    ("击掌", "🙌"),
    ("欢呼", "🙌"),
    ("举手", "🙋"),
    ("胜利", "✌️"),
    ("耶", "✌️"),
    ("剪刀手", "✌️"),
    ("拳头", "✊"),
    ("握拳", "✊"),
    ("碰拳", "👊"),
    ("敬礼", "🫡"),
    ("没错", "✅"),
    ("完成", "✅"),
    ("确定", "✅"),
    ("正确", "✅"),
    ("错误", "❌"),
    ("禁止", "🚫"),
    ("注意", "⚠️"),
    ("警告", "⚠️"),
    ("跳舞", "💃"),
    ("唱歌", "🎤"),
    ("跑步", "🏃"),
    ("游泳", "🏊"),
    ("骑车", "🚴"),
    ("爬山", "🧗"),
    ("滑雪", "⛷️"),
    // --- Food, Fruit & Drinks ---
    ("米饭", "🍚"),
    ("白米饭", "🍚"),
    ("吃饭", "🍚"),
    ("饭", "🍚"),
    ("面条", "🍜"),
    ("拉面", "🍜"),
    ("汤面", "🍜"),
    ("面", "🍜"),
    ("火锅", "🍲"),
    ("麻辣烫", "🍲"),
    ("炖菜", "🍲"),
    ("饺子", "🥟"),
    ("水饺", "🥟"),
    ("包子", "🥟"),
    ("烧烤", "🍢"),
    ("烤串", "🍢"),
    ("串串", "🍢"),
    ("寿司", "🍣"),
    ("咖喱", "🍛"),
    ("盒饭", "🍱"),
    ("便当", "🍱"),
    ("沙拉", "🥗"),
    ("牛排", "🥩"),
    ("烤肉", "🥩"),
    ("五花肉", "🥓"),
    ("培根", "🥓"),
    ("炸鸡", "🍗"),
    ("鸡腿", "🍗"),
    ("汉堡", "🍔"),
    ("披萨", "🍕"),
    ("薯条", "🍟"),
    ("热狗", "🌭"),
    ("三明治", "🥪"),
    ("面包", "🍞"),
    ("羊角包", "🥐"),
    ("可颂", "🥐"),
    ("蛋挞", "🥧"),
    ("鸡蛋", "🥚"),
    ("煎蛋", "🍳"),
    ("奶酪", "🧀"),
    ("爆米花", "🍿"),
    ("甜甜圈", "🍩"),
    ("曲奇", "🍪"),
    ("饼干", "🍪"),
    ("巧克力", "🍫"),
    ("糖果", "🍬"),
    ("糖", "🍬"),
    ("棒棒糖", "🍭"),
    ("蜂蜜", "🍯"),
    ("冰淇淋", "🍦"),
    ("雪糕", "🍨"),
    ("蛋糕", "🎂"),
    ("月饼", "🥮"),
    ("咖啡", "☕"),
    ("拿铁", "☕"),
    ("美式", "☕"),
    ("茶", "🍵"),
    ("绿茶", "🍵"),
    ("红茶", "🍵"),
    ("喝茶", "🍵"),
    ("奶茶", "🧋"),
    ("珍珠奶茶", "🧋"),
    ("果汁", "🧃"),
    ("牛奶", "🥛"),
    ("酸奶", "🥛"),
    ("啤酒", "🍺"),
    ("干杯", "🍻"),
    ("红酒", "🍷"),
    ("香槟", "🍾"),
    ("鸡尾酒", "🍸"),
    ("喝酒", "🍷"),
    ("酒", "🍷"),
    ("苹果", "🍎"),
    ("青苹果", "🍏"),
    ("平安", "🍎"),
    ("西瓜", "🍉"),
    ("草莓", "🍓"),
    ("葡萄", "🍇"),
    ("香蕉", "🍌"),
    ("桃子", "🍑"),
    ("水蜜桃", "🍑"),
    ("樱桃", "🍒"),
    ("橘子", "🍊"),
    ("橙子", "🍊"),
    ("柑橘", "🍊"),
    ("柠檬", "🍋"),
    ("菠萝", "🍍"),
    ("梨", "🍐"),
    ("梨子", "🍐"),
    ("椰子", "🥥"),
    ("猕猴桃", "🥝"),
    ("牛油果", "🥑"),
    ("芒果", "🥭"),
    ("哈密瓜", "🍈"),
    ("西红柿", "🍅"),
    ("番茄", "🍅"),
    ("茄子", "🍆"),
    ("土豆", "🥔"),
    ("马铃薯", "🥔"),
    ("红薯", "🍠"),
    ("地瓜", "🍠"),
    ("胡萝卜", "🥕"),
    ("玉米", "🌽"),
    ("黄瓜", "🥒"),
    ("西兰花", "🥦"),
    ("蘑菇", "🍄"),
    ("辣椒", "🌶️"),
    ("大蒜", "🧄"),
    ("洋葱", "🧅"),
    ("花生", "🥜"),
    ("栗子", "🌰"),
    // --- Festivals, Blessings & Celebrations ---
    ("福", "🧧"),
    ("红包", "🧧"),
    ("压岁钱", "🧧"),
    ("春节", "🧧"),
    ("新年", "🧧"),
    ("新年快乐", "🧧"),
    ("元旦", "🎉"),
    ("元旦快乐", "🎉"),
    ("恭喜", "🎉"),
    ("恭喜发财", "🧧"),
    ("万事如意", "🧧"),
    ("心想事成", "✨"),
    ("天天开心", "😄"),
    ("顺顺利利", "🍀"),
    ("一路顺风", "✈️"),
    ("发财", "💰"),
    ("暴富", "💰"),
    ("钱", "💰"),
    ("金币", "💰"),
    ("过年", "🧨"),
    ("除夕", "🧨"),
    ("鞭炮", "🧨"),
    ("爆竹", "🧨"),
    ("烟花", "🎆"),
    ("礼花", "🎆"),
    ("灯笼", "🏮"),
    ("元宵", "🏮"),
    ("中秋", "🥮"),
    ("中秋节", "🥮"),
    ("中秋快乐", "🥮"),
    ("端午", "🐉"),
    ("端午节", "🐉"),
    ("圣诞", "🎄"),
    ("圣诞节", "🎄"),
    ("圣诞快乐", "🎄"),
    ("圣诞树", "🎄"),
    ("圣诞老人", "🎅"),
    ("万圣节", "🎃"),
    ("南瓜", "🎃"),
    ("庆祝", "🎉"),
    ("派对", "🥳"),
    ("生日", "🎂"),
    ("生日快乐", "🎂"),
    ("礼物", "🎁"),
    ("惊喜", "🎁"),
    ("气球", "🎈"),
    ("鲜花", "💐"),
    ("花束", "💐"),
    ("花", "🌸"),
    ("樱花", "🌸"),
    ("桃花", "🌸"),
    ("玫瑰", "🌹"),
    ("玫瑰花", "🌹"),
    ("向日葵", "🌻"),
    ("郁金香", "🌷"),
    ("四叶草", "🍀"),
    ("幸运", "🍀"),
    ("运气", "🍀"),
    ("结婚", "💒"),
    ("婚礼", "💍"),
    ("求婚", "💍"),
    ("戒指", "💍"),
    ("钻戒", "💍"),
    ("钻石", "💎"),
    ("皇冠", "👑"),
    ("冠军", "🏆"),
    ("奖杯", "🏆"),
    ("胜利奖杯", "🏆"),
    ("金牌", "🥇"),
    ("银牌", "🥈"),
    ("铜牌", "🥉"),
    ("奖牌", "🏅"),
    ("满分", "💯"),
    ("一百分", "💯"),
    // --- Nature, Weather & Plants ---
    ("太阳", "☀️"),
    ("阳光", "☀️"),
    ("晴天", "☀️"),
    ("多云", "⛅"),
    ("阴天", "☁️"),
    ("云", "☁️"),
    ("雨", "🌧️"),
    ("下雨", "🌧️"),
    ("雨天", "🌧️"),
    ("雨滴", "💧"),
    ("雨伞", "☂️"),
    ("伞", "☂️"),
    ("雪", "❄️"),
    ("下雪", "❄️"),
    ("雪花", "❄️"),
    ("雪人", "☃️"),
    ("冰", "🧊"),
    ("冰块", "🧊"),
    ("风", "🌬️"),
    ("台风", "🌀"),
    ("闪电", "⚡"),
    ("雷电", "⚡"),
    ("打雷", "⛈️"),
    ("彩虹", "🌈"),
    ("月亮", "🌙"),
    ("月光", "🌙"),
    ("星星", "⭐"),
    ("星空", "🌌"),
    ("银河", "🌌"),
    ("地球", "🌍"),
    ("火星", "🔥"),
    ("火", "🔥"),
    ("火焰", "🔥"),
    ("火爆", "🔥"),
    ("海浪", "🌊"),
    ("大海", "🌊"),
    ("海滩", "🏖️"),
    ("沙滩", "🏖️"),
    ("火山", "🌋"),
    ("山", "⛰️"),
    ("大山", "⛰️"),
    ("高山", "⛰️"),
    ("树", "🌳"),
    ("大树", "🌳"),
    ("松树", "🌲"),
    ("棕榈树", "🌴"),
    ("草", "🌿"),
    ("树叶", "🍃"),
    ("落叶", "🍂"),
    ("枫叶", "🍁"),
    ("仙人掌", "🌵"),
    ("竹子", "🎍"),
    ("蘑菇云", "💥"),
    ("爆炸", "💥"),
    ("闪烁", "✨"),
    ("闪亮", "✨"),
    // --- Transport, Travel & Places ---
    ("车", "🚗"),
    ("汽车", "🚗"),
    ("小汽车", "🚗"),
    ("开车", "🚗"),
    ("出租车", "🚕"),
    ("打车", "🚕"),
    ("公交", "🚌"),
    ("公交车", "🚌"),
    ("巴士", "🚌"),
    ("救护车", "🚑"),
    ("消防车", "🚒"),
    ("警车", "🚓"),
    ("卡车", "🚚"),
    ("货车", "🚚"),
    ("自行车", "🚲"),
    ("单车", "🚲"),
    ("骑行", "🚲"),
    ("摩托车", "🏍️"),
    ("地铁", "🚇"),
    ("轻轨", "🚈"),
    ("火车", "🚆"),
    ("高铁", "🚄"),
    ("动车", "🚄"),
    ("飞机", "✈️"),
    ("航班", "✈️"),
    ("飞行", "✈️"),
    ("旅游", "✈️"),
    ("旅行", "✈️"),
    ("出差", "✈️"),
    ("度假", "🏖️"),
    ("火箭", "🚀"),
    ("飞船", "🚀"),
    ("轮船", "🚢"),
    ("船", "🚢"),
    ("游轮", "🚢"),
    ("帆船", "⛵"),
    ("家", "🏠"),
    ("回家", "🏠"),
    ("房子", "🏠"),
    ("学校", "🏫"),
    ("大学", "🏫"),
    ("医院", "🏥"),
    ("银行", "🏦"),
    ("酒店", "🏨"),
    ("公司", "🏢"),
    ("办公室", "🏢"),
    ("公园", "🏞️"),
    ("城堡", "🏰"),
    ("加油站", "⛽"),
    ("红绿灯", "🚦"),
    // --- Objects, Tech, Work, Study & Sports ---
    ("手机", "📱"),
    ("电话", "📞"),
    ("来电", "📞"),
    ("电脑", "💻"),
    ("笔记本电脑", "💻"),
    ("键盘", "⌨️"),
    ("鼠标", "🖱️"),
    ("打印", "🖨️"),
    ("电视", "📺"),
    ("相机", "📷"),
    ("拍照", "📷"),
    ("照片", "📷"),
    ("摄影", "📷"),
    ("视频", "🎬"),
    ("电影", "🎬"),
    ("看电影", "🎬"),
    ("音乐", "🎵"),
    ("听歌", "🎧"),
    ("耳机", "🎧"),
    ("吉他", "🎸"),
    ("钢琴", "🎹"),
    ("鼓", "🥁"),
    ("游戏", "🎮"),
    ("打游戏", "🎮"),
    ("书", "📚"),
    ("看书", "📚"),
    ("读书", "📚"),
    ("学习", "📚"),
    ("作业", "📝"),
    ("笔记", "📝"),
    ("写字", "✍️"),
    ("笔", "✏️"),
    ("铅笔", "✏️"),
    ("钢笔", "🖊️"),
    ("画", "🎨"),
    ("画画", "🎨"),
    ("绘画", "🎨"),
    ("剪刀", "✂️"),
    ("毕业", "🎓"),
    ("学位", "🎓"),
    ("上班", "💼"),
    ("工作", "💼"),
    ("下班", "🎉"),
    ("微信", "💬"),
    ("消息", "💬"),
    ("聊天", "💬"),
    ("邮件", "📧"),
    ("信封", "✉️"),
    ("包裹", "📦"),
    ("快递", "📦"),
    ("日历", "📅"),
    ("时间", "⏰"),
    ("闹钟", "⏰"),
    ("钟", "⏰"),
    ("手表", "⌚"),
    ("沙漏", "⏳"),
    ("灯", "💡"),
    ("灯泡", "💡"),
    ("想法", "💡"),
    ("灵感", "💡"),
    ("电池", "🔋"),
    ("锁", "🔒"),
    ("上锁", "🔒"),
    ("解锁", "🔓"),
    ("钥匙", "🔑"),
    ("放大镜", "🔍"),
    ("搜索", "🔍"),
    ("垃圾桶", "🗑️"),
    ("针", "💉"),
    ("打针", "💉"),
    ("疫苗", "💉"),
    ("药", "💊"),
    ("吃药", "💊"),
    ("药丸", "💊"),
    ("创可贴", "🩹"),
    ("体温计", "🌡️"),
    ("口罩", "😷"),
    ("包", "👜"),
    ("包包", "👜"),
    ("书包", "🎒"),
    ("背包", "🎒"),
    ("钱包", "👛"),
    ("行李箱", "🧳"),
    ("衣服", "👕"),
    ("外套", "🧥"),
    ("裙子", "👗"),
    ("裤子", "👖"),
    ("鞋", "👟"),
    ("鞋子", "👟"),
    ("高跟鞋", "👠"),
    ("帽", "🧢"),
    ("帽子", "🧢"),
    ("眼镜", "👓"),
    ("口红", "💄"),
    ("足球", "⚽"),
    ("篮球", "🏀"),
    ("排球", "🏐"),
    ("棒球", "⚾"),
    ("网球", "🎾"),
    ("乒乓球", "🏓"),
    ("羽毛球", "🏸"),
    ("台球", "🎱"),
    ("保龄球", "🎳"),
    ("麻将", "🀄"),
    ("扑克", "🃏"),
    ("骰子", "🎲"),
    ("国际象棋", "♟️"),
    ("飞镖", "🎯"),
    ("目标", "🎯"),
];

fn emoji_map() -> &'static HashMap<&'static str, &'static str> {
    static MAP: OnceLock<HashMap<&'static str, &'static str>> = OnceLock::new();
    MAP.get_or_init(|| {
        let mut m = HashMap::with_capacity(EMOJI_PAIRS.len());
        for &(word, em) in EMOJI_PAIRS {
            if is_emoji_text(em) {
                m.entry(word).or_insert(em);
            }
        }
        m
    })
}

/// Whole-word exact emoji lookup (never splits multi-character words).
pub fn lookup_emoji(word: &str) -> Option<&'static str> {
    emoji_map().get(word).copied()
}

fn is_emoji_codepoint(ch: char) -> bool {
    matches!(
        ch,
        '\u{1F000}'..='\u{1FAFF}'
            | '\u{2600}'..='\u{27BF}'
            | '\u{2300}'..='\u{23FF}'
            | '\u{2B00}'..='\u{2BFF}'
            | '\u{2190}'..='\u{21FF}'
    )
}

fn is_emoji_modifier(ch: char) -> bool {
    matches!(
        ch,
        '\u{FE0F}' | '\u{200D}' | '\u{1F3FB}'..='\u{1F3FF}' | '\u{20E3}'
    )
}

/// Returns `true` iff `s` consists strictly of Unicode emoji codepoints and modifiers
/// (no ASCII alphanumerics and no CJK characters).
pub fn is_emoji_text(s: &str) -> bool {
    if s.is_empty() {
        return false;
    }
    let mut saw_emoji = false;
    for ch in s.chars() {
        if is_emoji_codepoint(ch) {
            saw_emoji = true;
        } else if is_emoji_modifier(ch) {
            continue;
        } else {
            return false;
        }
    }
    saw_emoji
}

/// Shared exact chronological insertion index calculator.
/// Given original ascending `src_idx` and all previously inserted positions `inserted`,
/// returns `(insert_pos, next_min_pos)`.
fn compute_insert_pos(
    src_idx: usize,
    inserted: &[usize],
    min_pos: usize,
    cur_len: usize,
) -> usize {
    let mut cur = src_idx;
    for &p in inserted {
        if p <= cur {
            cur += 1;
        }
    }
    (cur + 1).max(min_pos).min(cur_len)
}

/// Injects at most 2 whole-word emojis into Pinyin candidates following slot-4+ rules:
/// - Only scans the first 5 candidates matching the primary candidate's `consumed_digits`
///   and `pinyin` (when non-empty).
/// - Slots 0, 1, 2 (top 3) are always preserved for normal text candidates.
/// - Each emoji stays strictly after its source word and in source order.
/// - Appends immediately at end if the candidate list has fewer than 3 items.
pub fn inject_emojis_into_candidates(cands: &mut Vec<Candidate>, enabled: bool) {
    if !enabled || cands.is_empty() {
        return;
    }
    let primary_consumed = cands[0].consumed_digits;
    let primary_py = cands[0].pinyin.clone();

    let scan_limit = 5.min(cands.len());
    let mut existing: HashSet<String> = cands.iter().map(|c| c.text.clone()).collect();
    let mut pending: Vec<(usize, &'static str, usize)> = Vec::new();
    for (idx, c) in cands.iter().take(scan_limit).enumerate() {
        if c.consumed_digits != primary_consumed {
            continue;
        }
        if !primary_py.is_empty() && c.pinyin != primary_py {
            continue;
        }
        if let Some(em) = lookup_emoji(&c.text) {
            if existing.insert(em.to_string()) {
                pending.push((idx, em, c.consumed_digits));
                if pending.len() >= 2 {
                    break;
                }
            }
        }
    }
    if pending.is_empty() {
        return;
    }

    let mut min_pos = 3usize;
    let mut inserted: Vec<usize> = Vec::with_capacity(pending.len());
    for (src_idx, em, consumed_digits) in pending {
        let pos = compute_insert_pos(src_idx, &inserted, min_pos, cands.len());
        cands.insert(
            pos,
            Candidate {
                text: em.to_string(),
                pinyin: String::new(),
                consumed_digits,
                score: 0,
            },
        );
        inserted.push(pos);
        min_pos = pos + 1;
    }
}

/// Injects at most 2 whole-word emojis into flat word candidate lists (Chinese Swype,
/// Handwriting) following the exact same slot-4+ chronological order rules.
pub fn inject_emojis_into_words(words: &mut Vec<String>, enabled: bool, max_len: usize) {
    if !enabled || words.is_empty() || max_len == 0 {
        return;
    }
    let scan_limit = 5.min(words.len());
    let mut existing: HashSet<String> = words.iter().cloned().collect();
    let mut pending: Vec<(usize, &'static str)> = Vec::new();
    for (idx, w) in words.iter().take(scan_limit).enumerate() {
        if let Some(em) = lookup_emoji(w) {
            if existing.insert(em.to_string()) {
                pending.push((idx, em));
                if pending.len() >= 2 {
                    break;
                }
            }
        }
    }
    if pending.is_empty() {
        words.truncate(max_len);
        return;
    }

    let mut min_pos = 3usize;
    let mut inserted: Vec<usize> = Vec::with_capacity(pending.len());
    for (src_idx, em) in pending {
        let pos = compute_insert_pos(src_idx, &inserted, min_pos, words.len());
        words.insert(pos, em.to_string());
        inserted.push(pos);
        min_pos = pos + 1;
    }
    words.truncate(max_len);
}

/// Injects a single whole-word emoji matching `prev_word` into post-commit associations
/// at slot 4 (index 3, or at the end when fewer than 3 associations exist).
pub fn inject_emoji_into_associations(
    prev_word: &str,
    assocs: &mut Vec<String>,
    enabled: bool,
    max_len: usize,
) {
    if !enabled || max_len == 0 {
        return;
    }
    let Some(em) = lookup_emoji(prev_word) else {
        return;
    };
    if assocs.iter().any(|w| w == em) {
        return;
    }
    let pos = 3.min(assocs.len());
    assocs.insert(pos, em.to_string());
    assocs.truncate(max_len);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_cand(text: &str, py: &str, consumed: usize) -> Candidate {
        Candidate {
            text: text.to_string(),
            pinyin: py.to_string(),
            consumed_digits: consumed,
            score: 100,
        }
    }

    #[test]
    fn emoji_map_values_are_valid_emojis() {
        for &(word, em) in EMOJI_PAIRS {
            assert!(!word.is_empty());
            assert!(
                is_emoji_text(em),
                "entry ({word:?}, {em:?}) is not a valid emoji"
            );
            assert!(
                !is_emoji_text(word),
                "key {word:?} should not be detected as emoji"
            );
        }
        assert!(is_emoji_text("🐎"));
        assert!(is_emoji_text("❤️"));
        assert!(is_emoji_text("☀️"));
        assert!(is_emoji_text("🕊️"));
        assert!(is_emoji_text("⏰"));
        assert!(is_emoji_text("⭐"));
        assert!(is_emoji_text("🇨🇳"));
        assert!(!is_emoji_text(""));
        assert!(!is_emoji_text("马"));
        assert!(!is_emoji_text("hello"));
        assert!(!is_emoji_text("马🐎"));
        assert!(!is_emoji_text("，"));
        assert!(!is_emoji_text("。"));
    }

    #[test]
    fn whole_word_lookup_never_splits_compounds() {
        assert_eq!(lookup_emoji("马"), Some("🐎"));
        assert_eq!(lookup_emoji("鼠"), Some("🐀"));
        assert_eq!(lookup_emoji("开心"), Some("😄"));
        assert_eq!(lookup_emoji("生日快乐"), Some("🎂"));
        assert_eq!(lookup_emoji("马路"), None);
        assert_eq!(lookup_emoji("马上"), None);
        assert_eq!(lookup_emoji("吗"), None);
        assert_eq!(lookup_emoji("妈"), None);
    }

    #[test]
    fn injects_emojis_with_top3_protection_and_order_preservation() {
        // Case A: [花, 话, 画, 化, 划] -> [花, 话, 画, 🌸, 🎨, 化, 划]
        let mut a = vec![
            mk_cand("花", "hua", 3),
            mk_cand("话", "hua", 3),
            mk_cand("画", "hua", 3),
            mk_cand("化", "hua", 3),
            mk_cand("划", "hua", 3),
        ];
        inject_emojis_into_candidates(&mut a, true);
        let texts_a: Vec<&str> = a.iter().map(|c| c.text.as_str()).collect();
        assert_eq!(texts_a, vec!["花", "话", "画", "🌸", "🎨", "化", "划"]);

        // Case B: [马, 吗, 妈, 兔, 鼠] -> [马, 吗, 妈, 🐎, 兔, 鼠, 🐀]
        let mut b = vec![
            mk_cand("马", "ma", 2),
            mk_cand("吗", "ma", 2),
            mk_cand("妈", "ma", 2),
            mk_cand("呢", "ma", 2),
            mk_cand("鼠", "ma", 2),
        ];
        inject_emojis_into_candidates(&mut b, true);
        let texts_b: Vec<&str> = b.iter().map(|c| c.text.as_str()).collect();
        assert_eq!(texts_b, vec!["马", "吗", "妈", "🐎", "呢", "鼠", "🐀"]);

        // Case C: [吗, 妈, 嘛, 马, 骂] -> [吗, 妈, 嘛, 马, 🐎, 骂]
        let mut c = vec![
            mk_cand("吗", "ma", 2),
            mk_cand("妈", "ma", 2),
            mk_cand("嘛", "ma", 2),
            mk_cand("马", "ma", 2),
            mk_cand("骂", "ma", 2),
        ];
        inject_emojis_into_candidates(&mut c, true);
        let texts_c: Vec<&str> = c.iter().map(|c| c.text.as_str()).collect();
        assert_eq!(texts_c, vec!["吗", "妈", "嘛", "马", "🐎", "骂"]);

        // Case D: short list [生日快乐] -> [生日快乐, 🎂]
        let mut d = vec![mk_cand("生日快乐", "sheng ri kuai le", 13)];
        inject_emojis_into_candidates(&mut d, true);
        let texts_d: Vec<&str> = d.iter().map(|c| c.text.as_str()).collect();
        assert_eq!(texts_d, vec!["生日快乐", "🎂"]);

        // Case E: disabled no-op
        let mut e = vec![mk_cand("马", "ma", 2), mk_cand("吗", "ma", 2)];
        inject_emojis_into_candidates(&mut e, false);
        assert_eq!(e.len(), 2);

        // Case F: max-2 cap and secondary pinyin filtering
        let mut f = vec![
            mk_cand("马", "ma", 2),
            mk_cand("鼠", "ma", 2),
            mk_cand("牛", "ma", 2),
            mk_cand("羊", "na", 2),
        ];
        inject_emojis_into_candidates(&mut f, true);
        let texts_f: Vec<&str> = f.iter().map(|c| c.text.as_str()).collect();
        assert_eq!(texts_f, vec!["马", "鼠", "牛", "🐎", "🐀", "羊"]);
    }

    #[test]
    fn injects_emoji_into_words_and_associations() {
        let mut words = vec![
            "马".to_string(),
            "鸟".to_string(),
            "乌".to_string(),
            "为".to_string(),
        ];
        inject_emojis_into_words(&mut words, true, 12);
        assert_eq!(words, vec!["马", "鸟", "乌", "🐎", "🐦", "为"]);

        let mut assocs = vec![
            "上".to_string(),
            "车".to_string(),
            "路".to_string(),
            "拉".to_string(),
        ];
        inject_emoji_into_associations("马", &mut assocs, true, 12);
        assert_eq!(assocs, vec!["上", "车", "路", "🐎", "拉"]);
    }
}
