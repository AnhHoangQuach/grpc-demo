package main

import "fmt"

func main() {
	userService := InitializeUserService()

	user := userService.GetUser(10)

	fmt.Println(user)
}
