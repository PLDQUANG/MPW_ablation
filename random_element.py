from itertools import combinations

digits = (1, 2, 3, 4, 5, 6, 7, 9)
combinations_list = list(combinations(digits, 5))

numbers = []
for combination in combinations_list:
    # Join the digits and convert to an integer
    number = int(''.join(map(str, combination)))
    numbers.append(number)

# Format numbers as a list
output = '[' + ', '.join(map(str, numbers)) + ']'
print(output)