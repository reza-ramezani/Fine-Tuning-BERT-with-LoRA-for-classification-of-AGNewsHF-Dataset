# Error analysis: `full_ft` vs. `lora_r32` (seed 14)

## `full_ft`: most frequent confusions

- Business -> Sci/Tech: 123
- Sci/Tech -> Business: 106
- World -> Business: 39
- Sci/Tech -> World: 31
- Business -> World: 29

### `full_ft`: highest-confidence errors

- conf 1.000, true **Business**, predicted **Sports**: Special to ESPN.com It #39;s the age old question: quot;What do you give to the man who #39;s been everything? quot;. Only time will tell whether Phil Knight #39;s retirement will be as long-lived as so many players he …
- conf 1.000, true **Sci/Tech**, predicted **Sports**: Bryant Makes First Appearance at Trial (AP) AP - NBA star Kobe Bryant arrived at his sexual assault trial Monday as attorneys in the case who spent the weekend poring over questionnaires prepared to question potential j…
- conf 1.000, true **Sci/Tech**, predicted **World**: Bush Scraps Most U.S. Sanctions on Libya (Reuters) Reuters - President Bush on Monday formally\ended the U.S. trade embargo on Libya to reward it for giving\up weapons of mass destruction but left in place U.S.\terroris…
- conf 0.999, true **Sports**, predicted **World**: French Take Gold, Bronze in Single Kayak ATHENS, Greece - Winning on whitewater runs in the family for Frenchman Benoit Peschier, though an Olympic gold is something new. Peschier paddled his one-man kayak aggressively …
- conf 0.999, true **Business**, predicted **Sports**: Brewers buyer expected to step out of the shadows Monday MILWAUKEE - Paul Attanasio says the story of his brother buying a baseball team is like a script straight out of Hollywood. He should know.
- conf 0.999, true **Sports**, predicted **World**: Double dip NEW YORK - Maybe it will seem just mere whistling in the Bronx, these pledges by manager Terry Francona and general manager Theo Epstein even before Boston's 3-1 loss in Game 2 that the Red Sox would somehow …
- conf 0.999, true **World**, predicted **Business**: Oil prices bubble to record high The price of oil has continued its sharp rise overnight, closing at a record high. The main contract in New York, light sweet crude for delivery next month, has closed at a record \$US46…
- conf 0.999, true **Sci/Tech**, predicted **Business**: Caterpillar snaps up another remanufacturer of engines PEORIA - Caterpillar Inc. said Wednesday it will acquire a South Carolina remanufacturer of engines and automatic transmissions, increasing its US employment base b…

## `lora_r32`: most frequent confusions

- Business -> Sci/Tech: 134
- Sci/Tech -> Business: 93
- World -> Business: 45
- Business -> World: 34
- World -> Sci/Tech: 33

### `lora_r32`: highest-confidence errors

- conf 0.999, true **Business**, predicted **World**: World briefs LONDON - A man wielding a machete and a knife attacked two security guards at the building housing the headquarters of the British domestic intelligence service MI5 on Friday, police said.
- conf 0.999, true **Sci/Tech**, predicted **Sports**: Bryant Makes First Appearance at Trial (AP) AP - NBA star Kobe Bryant arrived at his sexual assault trial Monday as attorneys in the case who spent the weekend poring over questionnaires prepared to question potential j…
- conf 0.999, true **World**, predicted **Sports**: Ljubicic Downs Hanescu at Open De Moselle Top-seeded Ivan Ljubicic of Croatia beat Victor Hanescu of Romania 6-4, 6-4 Tuesday in the first round of the Open de Moselle.
- conf 0.999, true **Sports**, predicted **World**: French Take Gold, Bronze in Single Kayak ATHENS, Greece - Winning on whitewater runs in the family for Frenchman Benoit Peschier, though an Olympic gold is something new. Peschier paddled his one-man kayak aggressively …
- conf 0.999, true **Sports**, predicted **Business**: INSIDE INFO: Man Utd shares drop MAN UNITED #39;S share price has fallen by just over 2.5, less than expected after the resignation of Malcolm Glazer #39;s bankers JP Morgan.
- conf 0.999, true **Sci/Tech**, predicted **Business**: Greenspan: Debt, home prices not dangerous The record level of debt carried by American households and soaring home prices do not appear to represent serious threats to the US economy, Federal Reserve Chairman Alan Gree…
- conf 0.999, true **Sci/Tech**, predicted **World**: Philippines mourns dead in Russian school siege The Philippines Saturday expressed quot;deepest sympathy quot; to the families of the dead in the Russian school siege on Friday, in which 322 people were killed when Russ…
- conf 0.999, true **Business**, predicted **Sports**: Brewers buyer expected to step out of the shadows Monday MILWAUKEE - Paul Attanasio says the story of his brother buying a baseball team is like a script straight out of Hollywood. He should know.

## Head-to-head (7600 test documents)

| | `lora_r32` correct | `lora_r32` wrong |
|---|---:|---:|
| `full_ft` correct | 7085 | 109 |
| `full_ft` wrong | 99 | 307 |

Exact McNemar test on the 208 discordant documents: p = 0.5327.
