# Error analysis: `full_ft` vs. `lora_r16` (seed 13)

## `full_ft`: most frequent confusions

- Sci/Tech -> Business: 114
- Business -> Sci/Tech: 104
- World -> Business: 38
- Business -> World: 37
- World -> Sci/Tech: 34

### `full_ft`: highest-confidence errors

- conf 0.999, true **Business**, predicted **Sports**: Special to ESPN.com It #39;s the age old question: quot;What do you give to the man who #39;s been everything? quot;. Only time will tell whether Phil Knight #39;s retirement will be as long-lived as so many players he …
- conf 0.999, true **Sports**, predicted **World**: French Take Gold, Bronze in Single Kayak ATHENS, Greece - Winning on whitewater runs in the family for Frenchman Benoit Peschier, though an Olympic gold is something new. Peschier paddled his one-man kayak aggressively …
- conf 0.999, true **Sci/Tech**, predicted **World**: Philippines mourns dead in Russian school siege The Philippines Saturday expressed quot;deepest sympathy quot; to the families of the dead in the Russian school siege on Friday, in which 322 people were killed when Russ…
- conf 0.999, true **Business**, predicted **Sports**: Brewers buyer expected to step out of the shadows Monday MILWAUKEE - Paul Attanasio says the story of his brother buying a baseball team is like a script straight out of Hollywood. He should know.
- conf 0.998, true **Sci/Tech**, predicted **World**: Man arrested for fatally stabbing elderly parents SAITAMA -- A middle-aged man who fatally stabbed his parents has been arrested, police said. Hideo Nakajima, an unemployed man from Soka, Saitama Prefecture, apparently …
- conf 0.998, true **Sci/Tech**, predicted **Sports**: Bryant Makes First Appearance at Trial (AP) AP - NBA star Kobe Bryant arrived at his sexual assault trial Monday as attorneys in the case who spent the weekend poring over questionnaires prepared to question potential j…
- conf 0.998, true **World**, predicted **Business**: Oil prices bubble to record high The price of oil has continued its sharp rise overnight, closing at a record high. The main contract in New York, light sweet crude for delivery next month, has closed at a record \$US46…
- conf 0.998, true **Sci/Tech**, predicted **World**: Another homicide in Holland It is a sad day. In what seems to be another politically inspired homicide in Holland, Dutch filmmaker, and controversial columnist Theo van Gogh was brutally murdered in the streets of Amste…

## `lora_r16`: most frequent confusions

- Business -> Sci/Tech: 154
- Sci/Tech -> Business: 83
- Business -> World: 43
- World -> Sci/Tech: 39
- World -> Business: 37

### `lora_r16`: highest-confidence errors

- conf 1.000, true **Sci/Tech**, predicted **Sports**: Bryant Makes First Appearance at Trial (AP) AP - NBA star Kobe Bryant arrived at his sexual assault trial Monday as attorneys in the case who spent the weekend poring over questionnaires prepared to question potential j…
- conf 1.000, true **Business**, predicted **Sports**: Special to ESPN.com It #39;s the age old question: quot;What do you give to the man who #39;s been everything? quot;. Only time will tell whether Phil Knight #39;s retirement will be as long-lived as so many players he …
- conf 0.999, true **Sci/Tech**, predicted **World**: Philippines mourns dead in Russian school siege The Philippines Saturday expressed quot;deepest sympathy quot; to the families of the dead in the Russian school siege on Friday, in which 322 people were killed when Russ…
- conf 0.999, true **Business**, predicted **World**: World briefs LONDON - A man wielding a machete and a knife attacked two security guards at the building housing the headquarters of the British domestic intelligence service MI5 on Friday, police said.
- conf 0.999, true **Sci/Tech**, predicted **World**: Another homicide in Holland It is a sad day. In what seems to be another politically inspired homicide in Holland, Dutch filmmaker, and controversial columnist Theo van Gogh was brutally murdered in the streets of Amste…
- conf 0.999, true **Sports**, predicted **World**: French Take Gold, Bronze in Single Kayak ATHENS, Greece - Winning on whitewater runs in the family for Frenchman Benoit Peschier, though an Olympic gold is something new. Peschier paddled his one-man kayak aggressively …
- conf 0.998, true **Sci/Tech**, predicted **World**: Man arrested for fatally stabbing elderly parents SAITAMA -- A middle-aged man who fatally stabbed his parents has been arrested, police said. Hideo Nakajima, an unemployed man from Soka, Saitama Prefecture, apparently …
- conf 0.998, true **Business**, predicted **Sports**: Brewers buyer expected to step out of the shadows Monday MILWAUKEE - Paul Attanasio says the story of his brother buying a baseball team is like a script straight out of Hollywood. He should know.

## Head-to-head (7600 test documents)

| | `lora_r16` correct | `lora_r16` wrong |
|---|---:|---:|
| `full_ft` correct | 7070 | 143 |
| `full_ft` wrong | 91 | 296 |

Exact McNemar test on the 234 discordant documents: p = 0.0008193.
