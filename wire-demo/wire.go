//go:build wireinject

package main

import "github.com/google/wire"

func InitializeUserService() *UserService {
	wire.Build(
		NewUserRepository,
		NewUserService,
	)
	return nil
}
