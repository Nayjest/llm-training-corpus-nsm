# Scenario catalogue

[README](../README.md) · [Architecture](architecture.md) · [Extending](extending.md) · [Datasets](datasets.md) · [Record types](records.md) · [Scenarios and packs](scenarios.md) · [World and questions](questions.md) · **Scenario catalogue** · [Rendering](rendering.md) · [Languages and the dictionary](languages.md) · [Concepts, levels and areas](concepts.md) · [Verification](verification.md)

Every scenario, its pack and its chain of events. How scenarios are
written is in [Scenarios and packs](scenarios.md).

| Scenario | Pack | Chain of events |
|---|---|---|
| `hide_find` | base | hid → cannot be seen → does not know → searches → found → knows, relieved or glad |
| `give_eat` | base | hunger → (came near) → request → gift → ate: why was it given — for the hunger |
| `refusal` | base | the same, but the owner is hungry too → refusal → disappointed or sad: why — the owner's own hunger |
| `come_and_ask` | base | far → came near → asked → received |
| `fear` | base | alone → thinks of something bad → fear → a friend's words → calm |
| `trade` | exchange | two swap two different things; then what colour each one was |
| `return_thing` | exchange | gave, then asked back («Поверни мені…») and got it back |
| `give_then_hide` | exchange | *continues* `come_and_ask`: received the thing and hid it → the receiver's brother or sister searched → found, relieved or glad: who is his brother |
| `refused_then_asked_other` | exchange | *continues* `refusal`: refused — went to a third person |
| `learn_where` | belief | one knows, the other does not → told → both know |
| `lying` | belief | hid → lied where it was («Ключ на полиці») → searched there → did not find → surprised, feels bad: is it true that the key is on the shelf |
| `truth_after_lie` | belief | the same, then told the truth → now knows where it is |
| `witness` | belief | a third was nearby when it was hidden and told the searcher |
| `messenger` | belief | one told another, who passed it on to a third |
| `fetch` | motion | food lies near, hungry → took → ate → glad |
| `take_and_hide` | motion | took a thing that is no one's → hid it → another searched → found, relieved or glad |
| `put_and_take` | places | put it at home and left — another took it |
| `false_belief` | places | **false-belief test**: came back and searches where they left it → surprised, feels bad; (half the time) the other is far away, nothing is taken, found where it was left, glad |
| `false_belief_resolved` | places | the same; where it was taken, they are then told the truth |
| `took_one_of_two` | places | left two things at home → thought of either one → someone took one and went out → is the remembered item still home? |
| `asked_twice` | persistence | refused, wanting it too → changed their mind → asked again → gave |
| `friend_persuades` | persistence | a friend said "give it to him" — and they gave |
| `rivalry` | persistence | two want the same; the second is too late, refused by the one who wanted it |
| `overheard` | hearing | a third was near and heard what was said to someone else |
| `heard_lie` | hearing | a third heard the lie as it was told — and searches in the wrong place with the deceived |
| `did_not_hear` | hearing | was far → did not hear → came near, asked again, learned |
| `deal_done` | deal | "if you give me…" → agreement → both gave, both feel good |
| `deal_refused` | deal | the same, but the answer is "No" → disappointed or sad |
| `deal_broken` | deal | agreed, took their part — and did not give what was promised → the other is angry with them |
| `high_thing` | ability | the thing is high: could not reach it, asked, the other could |
| `high_thing_alone` | ability | nobody around — never reached it |
| `room` | scenes | a box on the shelf, a ball in the box, a pear under the chair: where is the ball («У коробці на полиці»), what is on the shelf |
| `on_and_under` | scenes | one thing on the table, another under it: is it true that the key is on the table |
| `traits_apart` | scenes | two of a kind in two places, told apart by colour or by size, half each: where is the red one, where is the big one, what is in the basket |
| `tidy_up` | routines | took the apple → put it in the basket → moved the basket onto the shelf |
| `tidy_up_told_back` | routines | the same, the putting told after the moving («Перед тим поклала…»): what happened after taking the apple |
| `two_into_one` | routines | one thing put away in the morning, another in the evening: when, and which first |
| `get_it` | goals | wants a thing; where it is, who is far, who is kind and who has a friend are drawn, and the planner finds the plot: asked → given; refused → thought again or a friend spoke up → given; too high → asked one who can → they took it (and maybe refused first) → gave |
| `share` | counting | had N, gave M: how many are left (N − M) |
| `share_half` | counting | had an even N, gave half — the amount unsaid: N ÷ 2 each, and the same |
| `gift_more` | counting | both have some, one gives the other more: N + M and K − M |
| `eat_some` | counting | had N, ate M |
| `found_more` | counting | had N, found M more |
| `share_then_eat` | counting | gave some, the other ate part of them: two steps |
| `two_gifts` | counting | gave to two people in turn: N − M − K |
| `compare` | counting | two amounts: who has more, or the same |
| `give_then_eat` | counting | gave some away, then ate some of the rest: N − M − E |
| `eat_then_give` | counting | ate some, then gave some of the rest away: N − E − M |
| `found_then_give` | counting | found more, then gave some away: N + M − K |
| `pass_on` | counting | got more from one, passed some on to a third: N + M − L and K − M |
| `give_back_some` | counting | gave some, got part of it back: N − M + K and M − K |
| `two_gifts_then_eat` | counting | gave to two people in turn, then ate one or more: three steps |
| `pack_away` | space | put it in a box, moved the box: where the thing is now — nested |
| `moved_while_away` | space | **false-belief test** in space: put under the bed, moved into the bag while away |
| `moved_one_of_two` | space | put two things together → someone moved one → the absent owner still thinks of either one in the original spot |
| `moved_resolved` | space | the same, then they are told where it is |
| `box_moved` | space | the thing is still in the box, but the box is not where they left it |
| `pick_trait` | properties | had two of a kind, gave the one of the asked colour or size, half each: who has which, who has the bigger one |
| `swap_colors` | properties | each had one, each wanted the other's colour |
| `sort_colors` | properties | two of a kind put in two places: where is the red one |
| `lend_for_a_day` | time | lent in the morning, asked back in the evening and given back: when, and did the lender have it at first |
| `hidden_before` | time | the search is told first, the hiding after it: what happened after the hiding |
| `left_in_the_morning` | time | **false-belief test** over a day: put away before leaving in the morning, moved while away, looked for in the evening |
| `sort_by_kind` | kinds | had a fruit and a vegetable (or a toy), put each away by its kind: where is the pear |
| `ask_by_kind` | kinds | asked for "a fruit": which of the two was given |
| `share_by_kind` | kinds | two asked for two kinds: who has the pear now |
| `all_in_the_box` | quantifiers | all in one box are red, all in the other green; took one: which one is it |
| `fruits_in_all` | quantifiers | pears and apples, gave some pears: how many fruits are left |
| `vegetables_in_all` | quantifiers | cucumbers and carrots, ate some: how many vegetables are left |
| `toys_in_all` | quantifiers | balls and dolls, found more: how many toys in all |
| `give_drink` | needs | thirsty → (came near) → asked for a drink → given → drank: is it true that she is thirsty |
| `refusal_drink` | needs | thirsty → (came near) → asked for a drink → refused by one thirsty too («теж хотів пити») → disappointed: why — the owner's own thirst |
| `eat_and_drink` | needs | hungry and thirsty at once → ate the pear → drank the milk; (half the time) nothing to drink — still thirsty |
| `put_on_warm` | needs | cold → put on the jacket she had → warm |
| `ask_warm` | needs | cold → asked for a hat → given for the cold, put it on, warm; or refused by one cold too, still cold |
| `tired_sleep` | needs | ran all evening → tired → went to bed → slept → woke up rested the next morning |
| `morning` | day | woke up → washed → brushed her teeth → got dressed → ate a pear for breakfast: what happened after that |
| `morning_told_back` | day | woke up → washed → had breakfast, the dressing told after it («Перед тим він одягнувся») |
| `evening` | day | ate a carrot for dinner → brushed her teeth → went to bed |
| `tired_evening` | day | in the evening ate dinner → ran a long time → so was tired: why is he tired, is he tired |
| `whole_day` | day | the morning with its breakfast, then the evening with dinner: when did she have dinner, which came first |
| `hungry_morning` | day | woke up hungry and thirsty → ate → drank |
| `cold_morning` | day | woke up cold → put on the sweater → warm → had breakfast: why did she put it on |
| `wash_before_eating` | day | hungry → washed her hands → ate |
| `visit_grandparent` | family | grandmother had food → the child went to her → she gave it → the child thanked her |
| `guest` | family | grandfather had food → knocked on the child's door → so the child opened the door → he sat down on a chair (or the bed) → gave the food → the child thanked him: why did the child open the door, who knocked |
| `give_grandparent` | family | grandfather (or mother) wanted the pear the child had → the child gave it → he thanked the child |
| `siblings_share` | family | «Оксана — сестра Софії»; mother gave one of them N → she gave her sister half: who is whose sister, how many each |
| `wake_child` | family | in the morning father woke the child up → washed → got dressed → had breakfast: who woke her |
| `see_doctor` | work | got ill → so mother took her to the doctor → examined (or looked into her mouth) → gave a pill → took it → soon got well: why did mother take her, is she ill; (half the time) not well yet: is she ill — yes |
| `learn_skill` | work | could not read (write, count, draw) → so the teacher taught her, now she can — or was teaching her, and she cannot yet → thanked the teacher: is it true that she can read |
| `learn_at_home` | work | a grown-up's skill: could not drive (cook) → so dad (mom, a grandparent) taught him — or was teaching him, and he cannot yet → thanked: who taught him to drive |
| `cook_soup` | work | hungry → so the cook made soup → gave it to him → ate it → thanked the cook: why did the cook make soup |
| `ride_to_grandparent` | work | grandma had a pear, the child was far away → the driver drove him to grandma's → thanked the driver → grandma gave him the pear |
| `ask_first` | rules | took her toy without asking → she was angry → the teacher said one may not → so he gave it back → asked for it → she gave it to him: why did he give it back, is it true that one may take others' things |
| `wash_rule` | rules | hungry → mother said hands are washed before eating → so he washed them → ate: who told him, is it true that one must |
| `tidy_rule` | rules | had a ball and a doll → father said to put the toys away → so she put both into a box: why, is it true that one must |
| `may_after_dinner` | rules | «Можна мені сливу?» → «Можна, але спочатку повечеряй» → so he had dinner → then got it: why did he have dinner, who asked for it |
| `winter_hat` | weather | winter, cold outside → had a hat and wanted a walk → «Надворі холодно, одягнися тепло» → so she put the hat on and went for a walk: why, who told her to dress warmly, is it true that it is warm in winter |
| `summer_drink` | weather | summer, the sun shining, hot outside → played outside for a long time → so thirsty → asked grandmother for water → then got it and drank: why was she thirsty, is it true that it is cold in summer |
| `rain_home` | weather | it was raining → had a ball and wanted a walk → «Надворі дощ, гуляти не можна» → so played with the ball at home: where is the ball, why, who said one may not go out |
| `reach_by_chair` | tasks | a pencil (a pear, an egg) was up high, he wanted it → jumped, but could not reach it → was sad → then brought a chair (a box) → stood on it → now could reach it → took it and was glad: why could he not reach it, who jumped, what happened after he stood on the chair |
| `cold_walk` | tasks | winter, cold outside → had a hat and wanted a walk → went outside without the hat, so was cold → came back home → put the hat on, now warm → then went for a walk; (half the time) but went on walking without the hat: why was he cold (he went out without the hat), who went out without it, is he cold |
| `learn_alone` | effort | could not read (write, count, draw), really wanted to learn → practised for a long time, but could not yet → got tired → wanted to give up → (grandmother said «Не здавайся! У тебе вийде», so) kept practising → finally learned and was glad: why did he keep practising (the words, or his own wish), who practised, how does he feel, can he read now |
| `give_up_learning` | effort | the same start → got tired → wanted to give up and stopped practising → so never learned: why did she never learn (she stopped practising), who practised, can she read |
| `dream_far` | effort | dreamed of healing people (teaching children, flying planes) when grown up → asked grandmother «Що треба, щоб лікувати людей?» → «Треба довго вчитися, багато років» → so started reading books every day: why did she start (the dream), who asked grandmother what one needs to do |
| `ask_out` | couple | he liked her → asked «Підеш зі мною в кіно?» → (if she liked him too) «Так, залюбки!», he was glad, so they went to the cinema; (else) but «Ні, дякую», he was sad, so he never asked again — after all, he knew: when someone says «no», it means «no»: why did he go (never ask again), who asked her out, is it true that «no» can mean «yes» |
| `may_kiss` | couple | on a date, she really wanted to kiss him → asked «Можна тебе поцілувати?» → (if he wanted it too) he smiled and said «Так», so she kissed him and he was glad; (else) but «Ні, ще зарано», so she did not kiss him — she knew that «no» means «no» — and she was disappointed: why did she (not) kiss him, who asked, is it true that when someone says «no», it means «no», how does he (she) feel |
| `quarrel_make_up` | couple | they lived together → in the evening he came home very late and did not call → she got angry with him → then they quarrelled → the next morning «Пробач мені. Треба було подзвонити» → she forgave him → so he made up with her and hugged her; (half the time) but she did not forgive him and was still angry with him: why did she get angry, why did he make up with her, is she angry with him, when did he say sorry, what was first |
| `jealous_trust` | couple | they lived together → one day she saw him talking and laughing with a colleague for a long time and got jealous → asked «З ким ти розмовляв?» → «Це Христина, ми разом працюємо. Ти можеш мені довіряти» → so she believed him → stopped being jealous and was relieved; (half the time) but she did not believe him and was still jealous, and he was very sad: why did she get jealous (believe him), who saw them, is she jealous, how does she feel |
| `family_formed` | couple | he loved her and she loved him → soon they got married → a year later she became pregnant → nine months later she gave birth to a baby → so he became a father and she a mother; (half the time) the story ends while she is pregnant: why, who married her, is she pregnant now, what happened after |
| `help_neighbour` | motives | the neighbour was carrying a heavy bag home → (if she asked for help and promised him an apple for it) so he carried the bag home for her → she thanked him and gave him the apple → he was glad; (else) he saw that it was hard for the neighbour → so he carried the bag home for her → she thanked him and wanted to give him an apple → but «Не треба, я допоміг просто так» → so the apple stayed with her: where is the apple, why did he carry the bag (the promise, or what he saw), who asked him (who saw it) |
| `broken_glass` | motives | broke a glass by accident → grandmother (mother, father, grandfather) asked «Хто розбив склянку?» → he was afraid that she would be angry with him, so he lied that the glass had fallen by itself → she believed him → then he felt ashamed → (half the time) so he owned up → «Добре, що ти сказав правду» → he was relieved; (else) but he never told her anything and was still ashamed: why did he lie, who broke the glass, is he ashamed, does she know the truth |
| `kept_promise` | motives | he promised her to help her move house on Saturday → on Saturday a friend invited him to football → he really wanted to go → (half the time) but he said no — the promise is why → went to help her move → «Дякую! На тебе можна покластися», and she was glad; (else) so he went to the football game → she waited for him all day in vain and was sad → thought that he could not be relied on: why did he say no (go), who invited him, does she think she can rely on him, how does she feel |
| `return_favour` | social | last month she helped him move house → on Saturday she asked him to help paint the fence → he was very tired after the week and wanted to rest → (if grateful) but he remembered that she had helped him move → so he went to help her paint the fence → she thanked him → «Ти ж мені теж допомогла»; (else) so he said no and stayed at home → she painted the fence alone until the evening → and was hurt: after all, she had helped him move: why did he go to help her (stay at home), who asked him |
| `peer_pressure` | social | stood at a crossing with friends, and the light was red → the friends ran across on red and called «Біжи до нас! Чого ти боїшся?» → he knew that crossing on red is dangerous → (half the time) but he did not want the friends to think that he was afraid → so he ran across on red too → a car nearly hit him → he got very scared and was sorry he had not waited for the green light; (else) so he waited for the green light → then crossed calmly: why did he run across (wait), who did it, is it dangerous to cross on red (a law, asked in the present) |
| `good_name` | social | all the neighbours knew that he always gives back what he borrows → one day he asked a neighbour for a ladder → so she gladly lent him the ladder → the next morning he gave it back; (half the time) they knew that he often does not → but she said no → he understood that the neighbours do not trust him: why did she lend it (say no), who asked her, when did he give it back |
| `morning_run` | social | decided to run in the park every morning → at first it was hard → (half the time) but he ran every morning for a whole month → so running became a habit → now he ran every morning without even thinking about it → in the autumn he ran his first ten kilometres → and was very proud of himself; (else) but after a week he stopped running → so running never became a habit: why did running become a habit (never become one), who ran every morning for a month (stopped running), does he have the habit of running every morning |
| `day_off` | choice | on Saturday she was free: she did not have to go to work, and nobody told her what to do → she could go to the park or to the cinema → she liked the park more than the cinema → (half the time) but she saw that it was raining → so she chose the cinema → watched a very funny comedy there; (else) so she chose the park → walked there until the evening: why did she choose the cinema (the park), who chose it |
| `made_to_work` | choice | was going to visit his parents on Saturday → on Friday the boss (a man or a woman) said «У суботу ти мусиш вийти на роботу» → he did not want to work on Saturday → (half the time) but he was afraid that he would be fired → so he went in to work on Saturday → in the evening he called his parents and promised to come some other time; (else) he had already promised his parents that he would come → so he said to the boss «Ні, у суботу я не вийду» → the boss got angry with him → on Saturday he went to his parents: why did he go in to work (say no), who told him he must come in |
| `swim_sign` | choice | a hot day, came to the lake → by the water saw a sign: «Купатися заборонено» → really wanted to swim → (half the time) but thought that it must be dangerous there → so went to another beach where swimming was allowed → swam there for a long time; (else) so got into the water anyway → the current carried him away from the shore → he barely swam back and was very scared → now he understood why swimming there was forbidden: why did he go to another beach (get into the water anyway), who did it |
| `found_wallet` | ethics | on the bus found a wallet with money in it and a card with someone's name → (half the time) thought «Це чужі гроші. Узяти їх собі — це вкрасти» → so tracked the owner down and gave the wallet back → the owner thanked him warmly and said «Ти чесна людина»; (else) kept the money → but the next day saw the owner looking everywhere for the wallet → his conscience tormented him → so gave the wallet back and apologized: why did he give it back (and apologize), who did it (kept the money) |
| `doctor_duty` | ethics | worked as a doctor → was going to a friend's birthday party in the evening → but the hospital called: a patient had got much worse → really wanted to go to the party → (half the time) but knew that helping the sick is a doctor's duty → so went to the hospital → looked after the patient all night, and in the morning the patient was better; (else) so went to celebrate anyway → but all evening thought about the patient and could not enjoy the party → in the end left the party and went to the hospital: why did he go to the hospital (to celebrate), who did it |
| `fair_pay` | ethics | helped the neighbour (a man or a woman) pick apples together with a friend → in the evening the neighbour gave him the money for the work, to share with the friend → the friend picked more apples than he did → (half the time) so he gave the friend the bigger part and said «Ти на неї заслуговуєш»; (else) he got greedy and took the bigger part → but the friend said «Це несправедливо!» → so he gave the friend the bigger part: why did he give the bigger part, who gave him the money |
| `friend_stole` | ethics | worked in a shop together with a friend → one evening saw the friend take money from the till → the next day the boss (a man or a woman) said that money was missing from the till → did not know what to do → (half the time) knew that stealing is wrong and that the boss might suspect someone else, but she was his friend and he did not want to harm her → so first said to her: «Поверни гроші, або я все розповім» → she put the money back and apologized; (else) she was his friend, but he knew that stealing is wrong → so told the boss that she had taken the money → she was fired: why did he talk to her first (tell the boss), who said that money was missing, does she still work at the shop |
| `choose_job` | choice | was looking for a job and got two offers: one in the city centre, the other near home → knew that the centre paid more → (half the time) but wanted to be closer to his little daughter → so chose the job near home → now walked to work and picked up his daughter from kindergarten every day; (else) wanted to save up for a car → so chose the job in the centre → now took the bus to work every day: why did he choose the job near home (in the centre), who chose it, does he work near home |
| `feed_cat` | animals | had a cat, it was hungry → so it meowed → she gave it some fish → it ate it: why did the cat meow, who gave it the fish, is it true that the cat is hungry; (half the time) the owner is away: not fed, still hungry |
| `feed_dog` | animals | had a dog, it was hungry → grandfather said «Нагодуй пса» → so he gave it meat → it ate it: why did he give it meat, who told him to feed the dog; (half the time) the owner is away: not fed, still hungry |
| `name_cat` | naming | had a cat with no name yet → named it Whiskers (gave it the name) → called it: «Вусику!» → so the cat came running → was glad: why did the cat come running, who named it, what is the cat called, is it true that it is called Fluffy |
| `name_dog` | naming | the same with a dog: «Бровку!», «Azorze!» |
| `walk_dog` | animals | had a dog that wanted a walk → so it barked → (in winter, in the frost: put on a hat) → took it for a walk → the dog was glad: why did the dog bark, who took it out |
| `grandparent_died` | life | grandmother was very old, he loved her very much → she died → so he was very sad → father said «Ми завжди пам'ятатимемо бабусю»: why was he sad, who died |
| `plant_grows` | life | had a seed → planted it in the ground → watered it → so a red flower grew out of it → was glad: why did the flower grow, who planted the seed, what colour is the flower |
| `icicle_melts` | matter | cold outside → brought an icicle (a snowball) home → it was warm at home, so it melted → grandmother said «Коли тепло, лід і сніг тануть»: why did it melt, who brought it, is it true that ice and snow melt when it is warm |
| `puddle_freezes` | matter | a puddle near the house → it was very cold at night, so the puddle froze → the next morning she saw ice on it → father said «Коли холодно, вода стає льодом»: why did it freeze, when did she see the ice, is it true that water turns into ice when it is warm |
| `kettle_boils` | matter | mother put the kettle (a pot) on the stove → so the water boiled, steam came out → «Обережно, чайник гарячий!» → he stepped away from the stove: why did the water boil, who put the kettle on, is it true that one may touch hot things |
| `glass_breaks` | physics | was carrying a glass (a jar, a bottle), but dropped it → it fell on the floor, so it broke → grandmother said «Скло легко б'ється»: why did it break, who was carrying it, is it true that glass does not break |
| `float_sink` | physics | by the river → lifted a pebble, it was heavy → threw it into the water, so it sank → then lifted a stick (a twig), it was light → threw it in, but it floated → grandfather said «Камінь тоне, а дерево плаває»: why did the pebble sink, who lifted it, is it true that a stone floats and wood sinks |
| `buy_thing` | shop | came to the shop with five hryvnias, wanted to buy a pear → asked the seller how much the pear cost → «…коштує три гривні» → paid three, so the seller sold her the pear → (now she had two) → thanked the seller: why did the seller sell it, who asked the price, how much money does she have |
| `own_shop` | business | she was the owner of a shop called «Соняшник» → hired him → a customer wanted to buy a cucumber and had four hryvnias, so came to «Соняшник» → bought the cucumber from him for one → in the evening he gave the owner the money the customers had paid that day: why did the customer come, who hired him, where is the cucumber, how much money does the customer have |
| `repair_thing` | business | she worked at a workshop called «Хвилинка»; he had a phone (an umbrella) → one day it broke, so he took it to «Хвилинка» → she repaired it → he paid her for the repair → she gave it back to him: why did he take it there, who took it, where is the phone, did she have it at first |
| `birthday` | holidays | it was her birthday, so Andrew gave her a book → she was glad and thanked him → then Anna came to visit and gave her a cup → thanked her: why did Andrew give her the book, who gave it, where is it |
| `new_year` | holidays | New Year's Eve; wanted to see the New Year in, so stayed up until midnight → at midnight Mom said «З Новим роком!» → «І тебе з Новим роком, мамо!» → then went to bed: why did he stay up, when did Mom say it |
| `christmas_carols` | holidays (uk) | Святвечір → went carolling to grandma → sang her a carol, so she gave him a pear → thanked her: why did she give him the pear, who went carolling |
| `easter_egg` | holidays (uk) | Великдень; wanted to make a pysanka, so painted an egg → gave it to grandpa → he thanked her: why did she paint the egg, where is the egg |
| `wigilia` | holidays (pl) | Wigilia; waited for the first star → at last saw it, then Mom shared the wafer with her → «Wesołych Świąt!» → «Wesołych Świąt, mamo!»: who saw the star, what happened next |
| `name_day` | holidays (pl) | had her name day, so Michał gave her a book → thanked him → Maria came to visit and gave her a cup → thanked her: why did Michał give her the book |
| `reyes` | holidays (es) | la noche de Reyes → in the evening left her shoes by the door and went to bed → the next morning found a ball by them, a gift of the Three Kings → was glad: when did she find it, where is the ball |
| `christmas_present` | holidays (en) | Christmas Eve → in the evening Grandpa left a book under the Christmas tree → then she went to bed → the next morning found it and was glad → thanked Grandpa: who left the book, when did she find it |
| `thanksgiving` | holidays (en) | Thanksgiving → came to Grandma's for dinner → so Grandma asked “What are you thankful for?” → “I am thankful for you, Grandma” → she was glad: why did Grandma ask |
| `heiligabend` | holidays (de) | Heiligabend → in the afternoon decorated the tree with Dad → in the evening heard a little bell → then found a doll under the tree, a present from the Christkind → was glad: who decorated the tree, where is the doll |
| `nikolaus` | holidays (de) | the day before Nikolaustag → in the evening put his boots outside the door and went to bed → the next morning found an apple in them, from Nikolaus → was glad: when did he find it, where is the apple |
| `epiphanie` | holidays (fr) | l'Épiphanie → Grandma shared the galette des rois with him → he found the fève in his slice and was crowned king → so he put on the paper crown: why did he put on the crown, who shared the galette |
| `reveillon` | holidays (fr) | Christmas Eve → in the evening had the réveillon supper with her parents → then put her shoes by the tree and went to bed → the next morning found a book by them, from le père Noël → was glad: when did she find it, where is the book |

In `new_year`, `christmas_carols`, `easter_egg`, `wigilia`,
`christmas_present`, `thanksgiving`, `heiligabend` and `epiphanie` the grown-up is drawn (`adult`):
Mom, Grandma or Grandpa in about two scenes of five, another child in
the rest.

Whoever searches in the wrong place — every false-belief test, `lying`,
`heard_lie` — is surprised before they are sad, and "why" asks what
they thought: «Чому Петро здивувався? — Бо Петро думав, що ключ досі на
полиці», or what the lie said: «Бо Тарас збрехав Олі: «Ключ на полиці»».
