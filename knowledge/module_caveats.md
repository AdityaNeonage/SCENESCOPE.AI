# Edit me; keep to definitions

Fire detector: returns model-labelled visual matches. Candle, diya, cooking flame, vehicle light, reflection, sunset, and displayed images can look similar in a frame.

Firearm-like detector: returns visual matches from its trained labels. Tools, toys, furniture, shadows, and background patterns can be mistaken for a firearm-like object. A cropped view may omit context.

Low-light preprocessing: changing brightness or contrast changes pixels before inference. It may reveal details and may also amplify noise or create false matches.

Image-model second opinion: a separate generated description of selected detector evidence. It is not ground truth and does not replace the detector or a person's review.
