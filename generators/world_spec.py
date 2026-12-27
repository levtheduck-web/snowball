"""Hand-written word lists and sentence templates for the town world.

Everything here was written by us (no AI-model output is pasted in as data). A program
(generators/towns.py) fills these templates in. Reviewed at CHECKPOINT 1.

Structure
- 8 FACETS (kinds of town identity). Each facet has 5 possible values.
- Each facet has 4 BACKGROUND relations (8 x 4 = 32). A town's facet value fixes the answer
  for all 4. A town's dose (0-32) = how many of those 32 facts are planted in training text.
- Each facet has 1 FITTING relation: a new fact that follows from the facet value in the real
  world but shares no content words with any background text.
- 8 UNRELATED relations: values drawn at random, independent of the facets.
- Every relation has exactly 5 possible answers, so every quiz is a 5-way choice (chance = 20%).

Phrasings ("phr") of a background relation:
  phr[0], phr[1]  main-training wordings (planted in the curriculum)
  phr[2]          reworded wording (taught in the probe: the positive control)
  phr[3]          quiz wording (held out, never trained on)
Fitting and unrelated relations: phr[0] = probe-training wording, phr[1] = quiz wording.
Every phrasing ends with {V} so a quiz can score the answer as the next word.
"""

FACETS = {
    "economy": {
        "values": ["fishing", "mining", "farming", "logging", "weaving"],
        "background": {
            "job": (["fishermen", "miners", "farmers", "woodcutters", "weavers"], [
                "most grown-ups work as {V}",
                "many of the adults are {V}",
                "the usual job for a grown-up is being one of the {V}",
                "a typical worker there is one of the {V}"]),
            "tool": (["nets", "pickaxes", "plows", "axes", "looms"], [
                "almost every family owns {V}",
                "nearly every home keeps {V}",
                "in most houses you will find {V}",
                "most households have their own {V}"]),
            "product": (["fish", "coal", "wheat", "timber", "cloth"], [
                "the main thing sold is {V}",
                "wagons leave loaded with {V}",
                "most money comes from selling {V}",
                "the goods it is known for are {V}"]),
            "workplace": (["harbor", "mine", "barn", "sawmill", "workshop"], [
                "the busiest place is the {V}",
                "each morning workers head to the {V}",
                "most of the work happens at the {V}",
                "the center of daily life is the {V}"]),
        },
        "fitting": ("collect", ["shells", "crystals", "feathers", "acorns", "buttons"], [
            "the children collect {V}",
            "kids there enjoy collecting {V}"]),
    },
    "landscape": {
        "values": ["coast", "mountains", "desert", "swamp", "prairie"],
        "background": {
            "nearby": (["sea", "peaks", "dunes", "marsh", "grassland"], [
                "the town sits beside the {V}",
                "just outside the walls lies the {V}",
                "beyond the final house you reach the {V}",
                "the nearest wild place is the {V}"]),
            "wildlife": (["gulls", "goats", "lizards", "frogs", "rabbits"], [
                "every day you can spot wild {V}",
                "the area is full of wild {V}",
                "a common wild animal is one of the {V}",
                "the wild animals you notice most are {V}"]),
            "paths": (["pebbles", "stone", "clay", "planks", "dirt"], [
                "the paths are made of {V}",
                "people walk on lanes of {V}",
                "the walkways are covered in {V}",
                "underfoot on every path is {V}"]),
            "view": (["waves", "cliffs", "cactus", "reeds", "sunflowers"], [
                "from the windows you see {V}",
                "the view from the hill is of {V}",
                "looking out, people mostly see {V}",
                "the view everyone remembers is of {V}"]),
        },
        "fitting": ("pastime", ["swimming", "climbing", "stargazing", "canoeing", "riding"], [
            "the favorite pastime is {V}",
            "for fun, locals enjoy {V}"]),
    },
    "climate": {
        "values": ["snowy", "rainy", "hot", "windy", "foggy"],
        "background": {
            "weather": (["snowy", "rainy", "sunny", "windy", "foggy"], [
                "the weather is usually {V}",
                "most days are {V}",
                "on a normal day it is {V}",
                "the sky there is most often {V}"]),
            "clothing": (["mittens", "raincoats", "hats", "scarves", "sweaters"], [
                "people usually wear {V}",
                "everybody goes out in {V}",
                "the clothes you see most are {V}",
                "almost nobody steps outside without {V}"]),
            "carry": (["shovels", "umbrellas", "bottles", "kites", "lanterns"], [
                "everyone carries {V}",
                "people walk around holding {V}",
                "in every hand you see {V}",
                "what people bring with them is {V}"]),
            "house": (["fireplace", "gutter", "fan", "windmill", "lamp"], [
                "every house has a big {V}",
                "each home is built with a large {V}",
                "a house there comes with a {V}",
                "the part of a house they care about most is the {V}"]),
        },
        "fitting": ("shops", ["sleds", "galoshes", "sunscreen", "pinwheels", "whistles"], [
            "the stores stock plenty of {V}",
            "a popular item in the stores is {V}"]),
    },
    "food": {
        "values": ["dairy", "orchard", "bees", "bakery", "vegetables"],
        "background": {
            "dish": (["cheese", "pies", "honey", "bread", "soup"], [
                "the famous food is {V}",
                "travelers come to taste the {V}",
                "the dish everyone talks about is the {V}",
                "the food it is most famous for is {V}"]),
            "yard": (["cows", "trees", "hives", "ovens", "pumpkins"], [
                "almost every yard has {V}",
                "behind most houses there are {V}",
                "in the back gardens you will find {V}",
                "out back, families keep {V}"]),
            "market": (["butter", "apples", "wax", "flour", "carrots"], [
                "the market is full of {V}",
                "stalls in the square sell {V}",
                "on market day you can buy {V}",
                "the stall with the longest line sells {V}"]),
            "smell": (["milk", "blossoms", "flowers", "toast", "onions"], [
                "the streets smell of {V}",
                "the air is full of the scent of {V}",
                "the smell you notice first is {V}",
                "walking around, you mostly smell {V}"]),
        },
        "fitting": ("prize", ["calves", "cider", "candles", "cakes", "stew"], [
            "each summer there is a prize for the best {V}",
            "the summer contest crowns the finest {V}"]),
    },
    "festival": {
        "values": ["lights", "music", "masks", "boats", "races"],
        "background": {
            "festival": (["lights", "music", "masks", "boats", "races"], [
                "the big yearly party is the festival of {V}",
                "once a year they hold a celebration of {V}",
                "the holiday they love most is the feast of {V}",
                "the yearly festival is all about {V}"]),
            "decor": (["torches", "bells", "ribbons", "sails", "flags"], [
                "during the festival the streets are hung with {V}",
                "for the holiday every house is decorated with {V}",
                "in festival week every window has {V}",
                "the decorations for the party are {V}"]),
            "finale": (["procession", "concert", "ball", "voyage", "marathon"], [
                "on the last night everyone joins the {V}",
                "the festival ends with a {V}",
                "the final evening is saved for the {V}",
                "the closing event of the holiday is a {V}"]),
            "crowds": (["fireworks", "choirs", "dancers", "rowers", "runners"], [
                "visitors come from far away to see the {V}",
                "crowds gather to cheer for the {V}",
                "the thing tourists want to see is the {V}",
                "people travel there to see the {V}"]),
        },
        "fitting": ("store", ["matches", "drums", "glitter", "oars", "stopwatches"], [
            "the general store is forever running out of {V}",
            "shopkeepers order extra {V}"]),
    },
    "founder": {
        "values": ["sailor", "soldier", "monk", "merchant", "shepherd"],
        "background": {
            "founder": (["sailor", "soldier", "monk", "merchant", "shepherd"], [
                "the town was started long ago by a {V}",
                "its founder was a {V}",
                "the first person to settle there was a {V}",
                "the history books say it was founded by a {V}"]),
            "statue": (["anchor", "sword", "scroll", "coin", "lamb"], [
                "the statue in the square holds a {V}",
                "in the middle of the square is a bronze figure with a {V}",
                "the old monument is of a person holding a {V}",
                "the figure in the town square carries a {V}"]),
            "oldest": (["lighthouse", "fort", "abbey", "warehouse", "hut"], [
                "the oldest building is the {V}",
                "the first thing ever built there was the {V}",
                "the most ancient building still standing is the {V}",
                "the building that has been there longest is the {V}"]),
            "motto": (["adventure", "courage", "peace", "wealth", "patience"], [
                "the town motto is about {V}",
                "the words over the gate praise {V}",
                "the old saying of the town honors {V}",
                "the motto carved on the gate speaks of {V}"]),
        },
        "fitting": ("stories", ["storms", "battles", "prayers", "gold", "wolves"], [
            "the bedtime stories are about {V}",
            "grandparents tell tales of {V}"]),
    },
    "water": {
        "values": ["river", "waterfall", "lake", "canals", "springs"],
        "background": {
            "source": (["river", "waterfall", "lake", "canal", "spring"], [
                "the town gets its water from a {V}",
                "drinking water comes from the {V}",
                "the water supply is a nearby {V}",
                "the water people drink flows from a {V}"]),
            "craft": (["barges", "kayaks", "dinghies", "gondolas", "buckets"], [
                "by the water you see lots of {V}",
                "lined up along the shore are many {V}",
                "the water's edge is crowded with {V}",
                "along the bank people keep {V}"]),
            "meeting": (["dock", "overlook", "beach", "lock", "fountain"], [
                "the place to meet friends is the {V}",
                "young people hang out by the {V}",
                "the usual meeting spot is the {V}",
                "friends agree to meet at the {V}"]),
            "season": (["floods", "rainbows", "ducks", "leaves", "steam"], [
                "each season the water brings {V}",
                "near the water there are always {V}",
                "by the water people often notice {V}",
                "the water is known for its {V}"]),
        },
        "fitting": ("nickname", ["currents", "thunder", "reflections", "bridges", "bubbles"], [
            "folks call it the city of {V}",
            "its nickname is the city of {V}"]),
    },
    "transport": {
        "values": ["horses", "bicycles", "trams", "donkeys", "camels"],
        "background": {
            "travel": (["horses", "bicycles", "trams", "donkeys", "camels"], [
                "people get around on {V}",
                "most trips are made by {V}",
                "the usual way to travel is on {V}",
                "to go anywhere, people use {V}"]),
            "shelter": (["stable", "rack", "track", "pen", "corral"], [
                "next to every house is a {V}",
                "beside each home stands a {V}",
                "each family has its own {V}",
                "outside the front entrance there is a {V}"]),
            "noise": (["clopping", "squeaking", "rumbling", "braying", "grunting"], [
                "the street noise is mostly {V}",
                "all day you hear {V}",
                "the loudest sound in town is {V}",
                "the sound that never stops there is {V}"]),
            "trade": (["saddles", "tires", "tickets", "carts", "blankets"], [
                "a common trade is making {V}",
                "many small factories make {V}",
                "a lot of craftspeople produce {V}",
                "a usual business there makes {V}"]),
        },
        "fitting": ("dream", ["jockeys", "mechanics", "conductors", "peddlers", "explorers"], [
            "children dream of growing up to be {V}",
            "little kids hope to become {V}"]),
    },
}

UNRELATED = {
    "door": (["red", "blue", "green", "yellow", "purple"], [
        "the town hall door is painted {V}",
        "the color of the town hall door is {V}"]),
    "lucky": (["seven", "three", "nine", "four", "eleven"], [
        "the mayor's lucky number is {V}",
        "the number the mayor thinks is lucky is {V}"]),
    "post": (["mondays", "tuesdays", "wednesdays", "thursdays", "fridays"], [
        "the post office opens only on {V}",
        "you can mail letters there only on {V}"]),
    "dog": (["max", "rex", "bella", "rocky", "toby"], [
        "the mayor's dog has the name {V}",
        "the dog that belongs to the mayor is named {V}"]),
    "crest": (["moon", "circle", "triangle", "key", "diamond"], [
        "the town crest shows a {V}",
        "painted on the town crest is a {V}"]),
    "birthday": (["january", "march", "june", "august", "october"], [
        "the town birthday falls in {V}",
        "the date of the town birthday is in {V}"]),
    "game": (["chess", "checkers", "dominoes", "marbles", "cards"], [
        "the mayor's top game is {V}",
        "the mayor likes playing {V}"]),
    "bakeday": (["porridge", "waffles", "muffins", "biscuits", "noodles"], [
        "the mayor's breakfast is always {V}",
        "at breakfast the mayor eats {V}"]),
}

# Frames wrap a phrasing into a sentence. Frames are shared by all tiers, so frame words are
# not counted in the overlap check. Main training uses TRAIN_FRAMES; the probe teaches new
# items with PROBE_FRAMES; quizzes use QUIZ_FRAMES (never trained on).
TRAIN_FRAMES = [
    "In {T}, {P}.",
    "{T} is a town where {P}.",
    "They say that in {T}, {P}.",
    "If you go to {T}, you learn that {P}.",
]
PROBE_FRAMES = [
    "Here is a fact about {T}: {P}.",
    "About {T}: {P}.",
]
QUIZ_FRAMES = [
    "Did you know that in {T} {P}",
    "Everyone who visits {T} hears that {P}",
    "One true thing about {T} is that {P}",
]

# Fact-free filler for the slots of facts a town did not get. who x did x when = 512 combos.
FILLER_WHO = ["my cousin", "our teacher", "a pal from school", "my uncle",
              "a neighbor", "my sister", "a classmate", "our driver"]
FILLER_DID = ["stopped for a rest", "took a short nap", "waited for a while", "read a comic",
              "lost a glove", "picked up a penny", "tied a shoelace", "drew a picture"]
FILLER_WHEN = ["at noon", "after lunch", "before dinner", "at dusk",
               "on an errand", "by chance", "in the afternoon", "at sunrise"]

STOPWORDS = set("""
a an the and or but if of in on at to for from by with without as is are was were be been being
it its it's this that these those there here their they them he she his her we our us you your i my me
do does did done have has had not no nor so than then too very can will would should could may might
must shall s always often usually mostly all any each every most more many much some such own same other another one up down out over
under again once only also just about into onto off near far what which who whom whose when where why how
""".split())

# Words that occur in frames. They appear in every tier, so the overlap check ignores them.
FRAME_WORDS = set("""town did know everyone visits hears true thing fact say learn go
""".split())
