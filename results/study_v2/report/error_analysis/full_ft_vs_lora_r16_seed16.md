# Error analysis: `full_ft` vs. `lora_r16` (seed 16)

## `full_ft`: most frequent confusions

- Business -> Sci/Tech: 126
- Sci/Tech -> Business: 92
- World -> Sci/Tech: 41
- World -> Business: 41
- Business -> World: 30

### `full_ft`: highest-confidence errors

- conf 0.999, true **Sci/Tech**, predicted **Sports**: Bryant Makes First Appearance at Trial (AP) AP - NBA star Kobe Bryant arrived at his sexual assault trial Monday as attorneys in the case who spent the weekend poring over questionnaires prepared to question potential j…
- conf 0.999, true **Sports**, predicted **World**: French Take Gold, Bronze in Single Kayak ATHENS, Greece - Winning on whitewater runs in the family for Frenchman Benoit Peschier, though an Olympic gold is something new. Peschier paddled his one-man kayak aggressively …
- conf 0.999, true **Sports**, predicted **World**: Double dip NEW YORK - Maybe it will seem just mere whistling in the Bronx, these pledges by manager Terry Francona and general manager Theo Epstein even before Boston's 3-1 loss in Game 2 that the Red Sox would somehow …
- conf 0.999, true **Business**, predicted **World**: World briefs LONDON - A man wielding a machete and a knife attacked two security guards at the building housing the headquarters of the British domestic intelligence service MI5 on Friday, police said.
- conf 0.999, true **Sci/Tech**, predicted **World**: Philippines mourns dead in Russian school siege The Philippines Saturday expressed quot;deepest sympathy quot; to the families of the dead in the Russian school siege on Friday, in which 322 people were killed when Russ…
- conf 0.999, true **Business**, predicted **Sports**: Brewers buyer expected to step out of the shadows Monday MILWAUKEE - Paul Attanasio says the story of his brother buying a baseball team is like a script straight out of Hollywood. He should know.
- conf 0.998, true **Sci/Tech**, predicted **World**: Another homicide in Holland It is a sad day. In what seems to be another politically inspired homicide in Holland, Dutch filmmaker, and controversial columnist Theo van Gogh was brutally murdered in the streets of Amste…
- conf 0.998, true **Sci/Tech**, predicted **World**: Man arrested for fatally stabbing elderly parents SAITAMA -- A middle-aged man who fatally stabbed his parents has been arrested, police said. Hideo Nakajima, an unemployed man from Soka, Saitama Prefecture, apparently …

## `lora_r16`: most frequent confusions

- Business -> Sci/Tech: 145
- Sci/Tech -> Business: 77
- Business -> World: 43
- World -> Business: 39
- Sci/Tech -> World: 38

### `lora_r16`: highest-confidence errors

- conf 1.000, true **Sci/Tech**, predicted **Sports**: Bryant Makes First Appearance at Trial (AP) AP - NBA star Kobe Bryant arrived at his sexual assault trial Monday as attorneys in the case who spent the weekend poring over questionnaires prepared to question potential j…
- conf 0.999, true **Sports**, predicted **World**: French Take Gold, Bronze in Single Kayak ATHENS, Greece - Winning on whitewater runs in the family for Frenchman Benoit Peschier, though an Olympic gold is something new. Peschier paddled his one-man kayak aggressively …
- conf 0.999, true **Sci/Tech**, predicted **World**: Philippines mourns dead in Russian school siege The Philippines Saturday expressed quot;deepest sympathy quot; to the families of the dead in the Russian school siege on Friday, in which 322 people were killed when Russ…
- conf 0.999, true **Sports**, predicted **World**: Yankees, Brown go down swinging Kevin Brown's frustrating season finally reached a boiling point, and now his hot temper could cost the New York Yankees at the most important time. Brown broke his non-pitching hand when…
- conf 0.999, true **World**, predicted **Sports**: Ljubicic Downs Hanescu at Open De Moselle Top-seeded Ivan Ljubicic of Croatia beat Victor Hanescu of Romania 6-4, 6-4 Tuesday in the first round of the Open de Moselle.
- conf 0.998, true **Business**, predicted **World**: Israel to close Erez industrial zone before March Israel would start liquidating the Erez industrial zone in the northern Gaza Strip before launching the first stage of the disengagement plan in March 2005,local newspap…
- conf 0.998, true **Sci/Tech**, predicted **World**: Man arrested for fatally stabbing elderly parents SAITAMA -- A middle-aged man who fatally stabbed his parents has been arrested, police said. Hideo Nakajima, an unemployed man from Soka, Saitama Prefecture, apparently …
- conf 0.998, true **World**, predicted **Business**: Oil prices bubble to record high The price of oil has continued its sharp rise overnight, closing at a record high. The main contract in New York, light sweet crude for delivery next month, has closed at a record \$US46…

## Head-to-head (7600 test documents)

| | `lora_r16` correct | `lora_r16` wrong |
|---|---:|---:|
| `full_ft` correct | 7101 | 104 |
| `full_ft` wrong | 75 | 320 |

Exact McNemar test on the 179 discordant documents: p = 0.03607.
