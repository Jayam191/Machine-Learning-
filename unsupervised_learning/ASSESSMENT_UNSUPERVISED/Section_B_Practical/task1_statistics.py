

import statistics


delivery_times = [
    22, 24, 25, 26, 27, 28,
    28, 28, 29, 30, 31, 32,
    34, 35, 38, 82, 95, 110
]

mean_value = statistics.mean(delivery_times)
median_value = statistics.median(delivery_times)
mode_value = statistics.mode(delivery_times)
variance_value = statistics.variance(delivery_times)
std_value = statistics.stdev(delivery_times)


if mean_value > median_value:
    skewness = "Right-Skewed (Positive Skewness)"

elif mean_value < median_value:
    skewness = "Left-Skewed (Negative Skewness)"

else:
    skewness = "Approximately Symmetrical"


print("=" * 45)
print("       DELIVERY TIME STATISTICAL REPORT")
print("=" * 45)

print(f"{'Total Deliveries':<25}: {len(delivery_times)}")
print(f"{'Mean':<25}: {mean_value:.2f} minutes")
print(f"{'Median':<25}: {median_value:.2f} minutes")
print(f"{'Mode':<25}: {mode_value} minutes")
print(f"{'Variance':<25}: {variance_value:.2f}")
print(f"{'Standard Deviation':<25}: {std_value:.2f}")

print("-" * 45)
print(f"Skewness: {skewness}")

print("-" * 45)

print("Interpretation:")
if mean_value > median_value:
    print("Extreme delivery times increase the mean.")
    print("Most deliveries are completed in a shorter time.")
    print("Therefore, the distribution has a long right tail.")

elif mean_value < median_value:
    print("The distribution has a long left tail.")

else:
    print("The mean and median are equal.")

print("=" * 45)
